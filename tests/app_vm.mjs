// Shared loader for node-vm tests of app.js. app.js is an ES module whose imports
// (form-config.mjs, run-view.mjs) are provided here.
//
// run-view.mjs has no imports and only `export function|const|let` declarations, so
// appSource() prepends it as plain script code: its values then live in the test's
// vm realm (arrays and objects compare with deepStrictEqual against vm literals,
// exactly as when the code lived in app.js). form-config.mjs is injected as before.
import fs from 'node:fs';
import * as formConfig from '../src/giraffe/static/form-config.mjs';

export const APP_PATH = new URL('../src/giraffe/static/app.js', import.meta.url);
export const RUN_VIEW_PATH = new URL('../src/giraffe/static/run-view.mjs', import.meta.url);
export const appModules = Object.freeze({...formConfig});

function runViewScript() {
  const source = fs.readFileSync(RUN_VIEW_PATH, 'utf8');
  if (/^\s*import\s/m.test(source)) throw Error('run-view.mjs must not import anything');
  const lines = source.split('\n');
  for (const line of lines) {
    if (line.startsWith('export ') && !/^export (?:async )?(?:function|const|let) /.test(line)) {
      throw Error('Unsupported run-view.mjs export form: ' + line.slice(0, 80));
    }
  }
  return lines.map(line => line.startsWith('export ') ? line.slice('export '.length) : line).join('\n');
}

// run-view.mjs as script code, then app.js without its leading imports and trailing init().
export function appSource({keepInit = false} = {}) {
  let source = fs.readFileSync(APP_PATH, 'utf8');
  while (source.startsWith('import ')) {
    const end = source.indexOf(';\n');
    if (end < 0) throw Error('Unterminated import in app.js');
    source = source.slice(end + 2);
  }
  if (/^import\s/m.test(source)) throw Error('app.js has an import statement after its leading imports');
  return runViewScript() + '\n' + (keepInit ? source : source.replace(/\ninit\(\);\s*$/, ''));
}
