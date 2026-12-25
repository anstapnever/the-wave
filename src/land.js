// The bed under the shallow: gravel at about -.18 with soft bars and hollows. One formula for feet, props, mesh and shader.
const S = Math.sin;
export const WATER = 0, BED = -.18;
export const ground = (x, z) => BED + .020 * S(x / 7.3 + 1.7 * S(z / 11.9)) * S(z / 5.7 + .6) + .012 * S(x / 2.9 + z / 3.7 + 2.1) + .006 * S(x / 1.13 - z / .97);
export const GROUND = `float gnd(vec2 q){ return -.18 + .020*sin(q.x/7.3 + 1.7*sin(q.y/11.9))*sin(q.y/5.7 + .6) + .012*sin(q.x/2.9 + q.y/3.7 + 2.1) + .006*sin(q.x/1.13 - q.y/.97); }`;
