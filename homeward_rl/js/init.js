// Runs BEFORE the game's own script (Playwright add_init_script).
// 1. Freeze requestAnimationFrame: the game never advances on its own. Python drives every
//    frame through RL.step(), so a step always covers exactly the same game time
//    (lockstep), no matter how fast or slow the machine is.
// 2. Seedable Math.random, so episodes are reproducible.
(() => {
  window.requestAnimationFrame = () => 0;
  let s = 0x9e3779b9;
  window.__rlSeed = (seed) => { s = (seed >>> 0) || 0x9e3779b9; };
  Math.random = () => {            // mulberry32
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
})();
