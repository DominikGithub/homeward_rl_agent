// The game API for the RL agent. Injected after the game has loaded (window.game, window.HW).
//
//   RL.setup({ fast, zoom })      once per page
//   RL.reset({ seed, start, target, t0, fuel, hull })   → state
//   RL.step({ thrust, turn, borrow, land }, frames)    → state
//
// It reads the game's own objects (no screen capture) and feeds input by writing key codes
// straight into the game's input sets (no synthetic keyboard events).
(() => {
  const g = window.game, HW = window.HW, BODY = HW.BODY;
  const FRAME_MS = 50;                 // one frame = 0.05 s real time = 0.05 game days at 1x warp
  const P = [0, 0], V = [0, 0], Q = [0, 0];
  const noop = () => {};
  let cfg = { fast: true, zoom: 600, maxFps: 30 };
  let death = null;
  let draw = true;                     // watched browser: draw only the last frame of each step

  // remember why the ship died (the game only shows it on screen)
  const die = g.die.bind(g);
  g.die = (cause) => { death = cause; die(cause); };

  function setup(opts) {
    cfg = { ...cfg, ...opts };
    // never touch localStorage: parallel workers would overwrite each other's saves
    g.save = noop;
    // the Ship OS (nav) and fuel lifeline run expensive course searches every frame.
    // The agent has to learn to fly by itself, so they are off in every mode.
    g.nav.update = noop;
    g.lifeline.update = noop;
    if (cfg.fast) {
      // headless training: skip everything that only draws
      g.composer.render = noop;
      g.map.draw = noop;
      g.flight.update = noop;
      g.surface.update = function () { return null; };
      for (const k of ['updateCommon', 'flightMarkers', 'surfaceMarkers', 'navPanel', 'prompt', 'readout', 'alert',
        'setMode', 'where', 'keys', 'toast', 'log', 'dirty']) if (typeof g.ui[k] === 'function') g.ui[k] = noop;
      g.flash = noop;
    } else {
      // drawing is the slow part: at most maxFps frames per real second, so a watched
      // worker doesn't hold back the headless ones it is stepped in lockstep with
      const render = g.composer.render.bind(g.composer);
      let lastDraw = 0;
      g.composer.render = (...a) => {
        const now = performance.now();
        if (draw && now - lastDraw >= 1000 / cfg.maxFps) { lastDraw = now; render(...a); }
      };
    }
    return true;
  }

  // the game's parking orbit after a launch (copy of parkOrbit in src/nav.js)
  function parkOrbit(b, t) {
    const par = b.parent;
    const hill = par && par.GM ? b.orbitR * Math.cbrt(b.GM / (3 * par.GM)) : Infinity;
    const r = b.R * Math.min(2, Math.max(1.3, 0.5 * hill / b.R)), vo = Math.sqrt(b.GM / r);
    HW.bodyPos(b, t, P); HW.bodyVel(b, t, V);
    let ang = 0;
    if (par) { HW.bodyPos(par, t, Q); ang = Math.atan2(P[1] - Q[1], P[0] - Q[0]); }
    return {
      x: P[0] + Math.cos(ang) * r, z: P[1] + Math.sin(ang) * r,
      vx: V[0] + Math.sin(ang) * vo, vz: V[1] - Math.cos(ang) * vo,
      heading: Math.atan2(-Math.cos(ang), Math.sin(ang)),
    };
  }

  function pinCamera() {
    // the predicted path's length depends on the zoom: pin it, so every worker sees the same
    if (g.flight) { g.flight.zoom = cfg.zoom; g.flight.zoomT = cfg.zoom; }
  }

  function frame(last = true) {
    pinCamera();
    draw = last;
    g.frame(g.last + FRAME_MS);
  }

  // a fresh game, already in the parking orbit above `start`, heading for `target`
  function reset(o) {
    window.__rlSeed(o.seed || 1);
    death = null;
    g.hideScreens();
    g.ui.close && g.ui.close();
    g.map.toggle && g.map.toggle(false);
    g.launchCard(false);
    g.fresh();
    g.t = o.t0 || 0;
    const s = g.ship, start = BODY[o.start], target = BODY[o.target];
    g.refreshStats();
    s.fuel = Math.min(o.fuel ?? g.st.tankCap, g.st.tankCap);
    s.hull = Math.min(o.hull ?? g.st.hullMax, g.st.hullMax);
    s.rations = g.st.habCap;
    s.dose = 0;
    if (o.near) {
      // curriculum: start close to the target, roughly co-moving with it
      const n = o.near;
      HW.bodyPos(target, g.t, P); HW.bodyVel(target, g.t, V);
      s.x = P[0] + Math.cos(n.angle) * n.dist; s.z = P[1] + Math.sin(n.angle) * n.dist;
      s.vx = V[0] + Math.cos(n.vAngle) * n.dv; s.vz = V[1] + Math.sin(n.vAngle) * n.dv;
      s.heading = n.heading;
    } else {
      Object.assign(s, parkOrbit(start, g.t));
    }
    g.visited.add(start.id);
    g.flags.navIntro = true;          // skip the one-time Ship OS briefing (it pauses the game)
    g.stats.launches = 1;
    g.enterFlight();
    g.waypointBody = target;
    g.warpIdx = 0;
    g.paused = false;
    g.input.down.clear(); g.input.pressed.clear();
    frame();                          // one frame so bodies, prediction and landCand exist
    return state(target);
  }

  function setKeys(a) {
    const d = g.input.down;
    d.clear();
    if (a.thrust === 1) d.add('KeyW');
    else if (a.thrust === 2) d.add('KeyS');
    if (a.turn === 1) d.add('KeyA');
    else if (a.turn === 2) d.add('KeyD');
    if (a.borrow) d.add('ShiftLeft');
  }

  // run `frames` frames with the action held. Landing (L) is a macro action: once the
  // game's landing autopilot takes over, keep running (hands off) until it lands or quits.
  function step(a, frames, targetId, maxAutoFrames = 2000) {
    const target = BODY[targetId];
    let n = 0, landPressed = false;
    if (a.land && g.state === 'flight' && !g.autopilot) {
      g.input.down.clear();
      g.input.pressed.add('KeyL');
      frame(!g.autopilot); n++;
      landPressed = true;
      while (g.state === 'flight' && g.autopilot && g.autopilot.mode === 'land' && n < maxAutoFrames) {
        g.input.down.clear();
        frame(false); n++;
      }
      g.input.down.clear();
      if (!cfg.fast) { draw = true; g.composer.render(); }   // show where the landing ended
    } else {
      for (let i = 0; i < frames && g.state === 'flight'; i++) {
        setKeys(a);
        frame(i === frames - 1); n++;
      }
      g.input.down.clear();
    }
    const out = state(target);
    out.frames = n;
    out.landPressed = landPressed;
    return out;
  }

  function bodyInfo(b, s) {
    if (!b) return null;
    HW.bodyPos(b, g.t, P); HW.bodyVel(b, g.t, V);
    return { id: b.id, kind: b.kind, R: b.R, ring: b.ring || 0, GM: b.GM,
      dx: P[0] - s.x, dz: P[1] - s.z, dvx: V[0] - s.vx, dvz: V[1] - s.vz };
  }

  // everything the agent may know, in world units (Python turns it into the observation)
  function state(target) {
    const s = g.ship, st = g.st;
    const sys = g.env && g.env.sys;
    const pred = g.pred || {};
    const lc = g.landCand;
    const m = st.dry + s.fuel * 0.05 + Object.values(s.cargo).reduce((a, b) => a + b, 0) * 0.03 + s.rations * 0.01;
    return {
      t: g.t,
      mode: g.state,                       // 'flight' | 'surface' | 'dead'
      landed: g.landed,
      death,
      ship: { x: s.x, z: s.z, vx: s.vx, vz: s.vz, heading: s.heading, fuel: s.fuel, tankCap: st.tankCap,
        hull: s.hull, hullMax: st.hullMax, acc: st.thrust / m, turnRate: g.turnRate },
      target: bodyInfo(target, s),
      star: sys && sys.star ? bodyInfo(sys.star, s) : null,
      near: bodyInfo(g.nearBody, s),
      nearD: Number.isFinite(g.nearD) ? g.nearD : 1e6,
      landCand: lc ? { id: lc.body.id, rel: lc.rel, dist: lc.dist } : null,
      ringBody: g.ringBody ? g.ringBody.id : null,
      autopilot: g.autopilot ? g.autopilot.mode : null,
      // the dashed "where you drift" path the player sees on screen
      pred: {
        closest: Number.isFinite(pred.closest) ? pred.closest : 1e6,
        closestIn: Number.isFinite(pred.ct) ? pred.ct - g.t : 0,
        end: pred.end ? pred.end.id : null,
        endKind: pred.end ? pred.end.kind : null,
        endIn: pred.end ? pred.endT - g.t : 0,
        horizon: pred.horizon || 0,
      },
    };
  }

  window.RL = { setup, reset, step, state: () => state(g.waypointBody), ready: true,
    _frame: frame, isFast: () => cfg.fast,
    // draw the current scene now (still at most maxFps per second)
    _draw: () => { if (!cfg.fast) { draw = true; g.composer.render(); } } };
})();
