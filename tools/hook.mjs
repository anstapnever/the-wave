// lets node read the film's modules: 'three' comes from the project's own vendor folder
import { registerHooks } from 'node:module'; import { pathToFileURL } from 'node:url'; import path from 'node:path';
const V = (p) => ({ url: pathToFileURL(path.resolve('vendor', p)).href, shortCircuit: true, format: 'module' });
registerHooks({ resolve(s, c, next) { if (s === 'three') return V('three-build/three.module.js'); if (s.startsWith('three/addons/')) return V('jsm/' + s.slice(13)); if (s.startsWith('three/examples/jsm/')) return V('jsm/' + s.slice(19)); return next(s, c); } });
