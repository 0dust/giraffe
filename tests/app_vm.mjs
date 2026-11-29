// Shared loader for node-vm tests of app.js. app.js is an ES module whose imports
// (form-config.mjs, run-view.mjs) are loaded here and injected into the vm context.
import fs from 'node:fs';
import * as formConfig from '../src/giraffe/static/form-config.mjs';
import * as runView from '../src/giraffe/static/run-view.mjs';

export const APP_PATH = new URL('../src/giraffe/static/app.js', import.meta.url);
export const appModules = Object.freeze({...formConfig, ...runView});

// app.js without its leading import statements and its trailing init() call.
export function appSource({keepInit = false} = {}) {
  let source = fs.readFileSync(APP_PATH, 'utf8');
  while (source.startsWith('import ')) {
    const end = source.indexOf(';\n');
    if (end < 0) throw Error('Unterminated import in app.js');
    source = source.slice(end + 2);
  }
  if (/^import\s/m.test(source)) throw Error('app.js has an import statement after its leading imports');
  return keepInit ? source : source.replace(/\ninit\(\);\s*$/, '');
}
