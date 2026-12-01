// Shared loader for node-vm tests of app.js.
//
// app.js is linked and evaluated as a real ES module inside the test's vm context
// (vm.SourceTextModule, enabled by tests/conftest.py through NODE_OPTIONS). Its
// imports resolve to the real form-config.mjs and run-view.mjs, evaluated in the
// same context, so arrays and objects compare with deepStrictEqual against vm
// literals. A name app.js uses without importing it throws a ReferenceError here
// exactly as it does in the browser: nothing from those modules is a global.
//
// Test code runs inside the app.js module scope (direct eval), so it can read and
// replace app.js's own bindings. Names that app.js does not bind itself but
// form-config or run-view exports, or the run view object returns, are declared as
// constants for the test code only: app.js cannot see them, and assigning one throws.
import fs from 'node:fs';
import vm from 'node:vm';

export const STATIC_URL = new URL('../src/giraffe/static/', import.meta.url);
export const APP_PATH = new URL('app.js', STATIC_URL);
export const RUN_VIEW_PATH = new URL('run-view.mjs', STATIC_URL);

if (typeof vm.SourceTextModule !== 'function') {
  throw Error('tests/app_vm.mjs needs node --experimental-vm-modules (tests/conftest.py sets NODE_OPTIONS)');
}

const EVALUATE = '__giraffeTestEvaluate';
const RUN_VIEW_NAMESPACE = '__giraffeTestRunView';
const FORM_CONFIG_NAMESPACE = '__giraffeTestFormConfig';

// app.js as module source, without the trailing init() unless the test starts the app itself.
function appModuleSource(keepInit, source) {
  const body = keepInit ? source : source.replace(/\ninit\(\);\s*$/, '\n');
  if (!keepInit && body === source) throw Error('app.js no longer ends with init();');
  return `${body}
import * as ${RUN_VIEW_NAMESPACE} from './run-view.mjs';
import * as ${FORM_CONFIG_NAMESPACE} from './form-config.mjs';
export function ${EVALUATE}(code) { return eval(code); }
`;
}

function moduleFile(url, context, cache) {
  const key = url.href.replace(/[?#].*$/, '');
  if (!cache.has(key)) {
    cache.set(key, new vm.SourceTextModule(fs.readFileSync(new URL(key), 'utf8'), {context, identifier: key}));
  }
  return cache.get(key);
}

// Link app.js in `context` and return {run(code)}; `run` evaluates test code in the app.js module scope.
// `source` replaces app.js text (tests of this loader only).
export async function loadApp(context, {keepInit = false, source = fs.readFileSync(APP_PATH, 'utf8')} = {}) {
  if (!vm.isContext(context)) vm.createContext(context);
  const cache = new Map();
  const app = new vm.SourceTextModule(appModuleSource(keepInit, source), {context, identifier: APP_PATH.href});
  await app.link((specifier, referencing) => {
    const url = new URL(specifier, referencing.identifier);
    if (url.protocol !== 'file:' || !url.href.startsWith(STATIC_URL.href)) {
      throw Error(`app.js test loader cannot resolve ${specifier}`);
    }
    return moduleFile(url, context, cache);
  });
  const evaluate = app.namespace[EVALUATE];
  // The module body (and so createRunView) runs here; init() runs only with keepInit.
  await app.evaluate();
  const bound = name => {
    try { evaluate(name); return true; } catch (error) {
      if (error?.name === 'ReferenceError') return false;
      throw error;
    }
  };
  let prelude = null;
  const testPrelude = () => {
    if (prelude == null) {
      const names = new Set([RUN_VIEW_NAMESPACE, FORM_CONFIG_NAMESPACE, 'runView'].flatMap(name => Object.keys(evaluate(name))));
      const free = [...names].filter(name => /^[A-Za-z_$][\w$]*$/.test(name) && !bound(name));
      prelude = free.length ? `const {${free.join(',')}}={...${FORM_CONFIG_NAMESPACE},...${RUN_VIEW_NAMESPACE},...runView};\n` : '';
    }
    return prelude;
  };
  return {context, run: code => evaluate(testPrelude() + code)};
}
