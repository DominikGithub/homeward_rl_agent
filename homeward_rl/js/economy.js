// The economy scenario's game API: mine, craft, build, install, store, wait, travel.
// Injected after bridge.js. Needs window.HWCFG (the game's src/config.js, see browser.py).
//
//   RL.econSetup({ worlds, arrival })   once per page: survey the worlds' deposits (arrival: final scenario)
//   RL.econReset({ seed, start, t0, extra })   → state
//   RL.econAct([kind, arg], actions)          → { ok, why, days, state, mask }
//   RL.arrival()                              → the final scenario's estimate of the voyage home
//
// Every action calls the same game functions as the buttons in the game's panels (g.craft,
// g.install, g.confirmPlace, g.moveAll, g.land, …). Walking, mining and travelling cost game
// time, which is passed with the game's own life and colony ticks (extractors keep digging).
(() => {
  const g = window.game, HW = window.HW, BODY = HW.BODY, C = window.HWCFG;
  const P = [0, 0], V = [0, 0];
  const RUN = 6.5 * 1.75;          // astronaut running speed, units per real second (= per game day at 1x)
  const MINE_RATE = 5;             // units mined per game day while holding E
  const SCOOP_R = 1.55;            // gas giants: circle in the helium layer at 1.55 R
  let worlds = [], survey = {}, withArrival = false;

  // ------------------------------------------------------------ helpers (copies of src/ship.js)
  const cargoUsed = (s) => Object.values(s.cargo).reduce((a, b) => a + b, 0);
  const mass = () => g.st.dry + g.ship.fuel * C.PHYS.fuelMass + cargoUsed(g.ship) * C.PHYS.cargoMass + g.ship.rations * C.PHYS.rationMass;
  const fuelForDv = (dv) => { const m0 = mass(); return (m0 - m0 / Math.exp(dv / g.st.ve)) / C.PHYS.fuelMass; };
  const pools = () => { const p = [g.ship.cargo], b = landedBase(); if (b) p.push(b.storage); return p; };
  const have = (k) => pools().reduce((n, p) => n + (p[k] || 0), 0);
  const canAfford = (cost, times = 1) => !cost || Object.keys(cost).every(k => have(k) >= cost[k] * times);
  const landedBase = () => (g.state === 'surface' && g.landed ? g.colony.base(g.landed) : null);
  const free = () => Math.max(0, g.st.cargoCap - cargoUsed(g.ship));

  // puts n of k in the hold; what doesn't fit goes to this world's base (if any)
  function stow(k, n) {
    const a = Math.min(free(), n);
    if (a > 0) g.ship.cargo[k] = (g.ship.cargo[k] || 0) + a;
    let rest = n - a;
    const base = landedBase();
    if (rest > 0 && base) { base.storage[k] = (base.storage[k] || 0) + rest; rest = 0; }
    return n - rest;
  }

  // let game time pass: rations, radiation, extractors, depots (the game's own ticks)
  function pass(days, along = null) {
    let left = days;
    while (left > 1e-9) {
      const d = Math.min(left, 5);
      if (along) { const f = 1 - (left - d / 2) / days; g.ship.x = along[0] + (along[2] - along[0]) * f; g.ship.z = along[1] + (along[3] - along[1]) * f; }
      g.t += d;
      g.env = HW.envAt(g.ship.x, g.ship.z);
      if (g.state === 'surface') { const b = BODY[g.landed]; HW.bodyPos(b, g.t, P); g.ship.x = P[0]; g.ship.z = P[1]; }
      g.lifeTick(d);
      g.colonyTick(d);
      left -= d;
      if (g.state === 'dead') break;
    }
  }

  // ------------------------------------------------------------ setup: survey every world once
  function econSetup(o) {
    worlds = o.worlds;
    withArrival = !!o.arrival;        // the final scenario: estimate the arrival every step
    for (const id of worlds) {
      const b = BODY[id];
      if (!b.landable) { survey[id] = []; continue; }
      g.surface.enter(g, b);
      survey[id] = g.surface.deposits.map(d => ({ type: d.type, amount: d.amount }));
      g.surface.leave();
    }
    return survey;
  }

  function econReset(o) {
    window.__rlSeed(o.seed || 1);
    g.hideScreens();
    g.ui.close && g.ui.close();
    g.launchCard(false);
    g.fresh();
    g.atGiant = null;
    g.t = o.t0 || 0;
    g.flags.navIntro = true;
    const ex = o.extra || {};
    if (ex.modules) Object.assign(g.ship.modules, ex.modules);
    g.refreshStats();
    if (ex.cargo) Object.assign(g.ship.cargo, ex.cargo);
    if (ex.fuel != null) g.ship.fuel = Math.min(ex.fuel, g.st.tankCap);
    g.land(BODY[o.start], true);
    g.warpIdx = 0;
    show();
    return econState();
  }

  // ------------------------------------------------------------ actions
  // each returns '' (done) or why it could not be done; mask() asks the same questions
  // without doing anything (dry = true)
  const ACT = {
    mine(res, dry) {
      if (g.state !== 'surface') return 'not landed';
      const sv = g.surface;
      const deps = sv.deposits.filter(d => d.obj && d.type === res && d.left > 0.5);
      if (!deps.length) return `no ${res} here`;
      if (free() < 1 && !landedBase()) return 'hold full';
      if (dry) return '';
      deps.sort((a, b) => a.u.angleTo(sv.pu) - b.u.angleTo(sv.pu));
      const d = deps[0];
      // walk there (time), then hold E
      const walk = Math.max(0, d.u.angleTo(sv.pu) * sv.Rs - 2.4) / RUN;
      const toward = sv.pu.clone().sub(d.u);
      if (toward.lengthSq() < 1e-9) toward.set(1, 0, 0);
      toward.normalize();
      sv.pu.copy(d.u).addScaledVector(toward, 2.4 / sv.Rs).normalize();
      sv.pf.copy(d.u).sub(sv.pu).normalize(); sv.reorth();
      pass(walk);
      const got = stow(res, Math.min(10, d.left));
      d.left -= got;
      g.stats.mined[res] = (g.stats.mined[res] || 0) + got;
      g.surfaceState(g.landed).mined[d.idx] = Math.max(0, d.left);
      if (d.left <= 0.5) sv.removeDeposit(d);
      pass(got / MINE_RATE);
      return got > 0 ? '' : 'hold full';
    },

    craft(id, dry) {
      const r = C.RECIPES.find(x => x.id === id), s = g.ship, st = g.st;
      if (r.at && !(g.state === 'surface' && g.colony.has(g.landed, r.at))) return `needs a ${r.at} on this world`;
      if (!canAfford(r.in)) return 'not enough materials';
      if (r.out.fuel && s.fuel >= st.tankCap - 0.5) return 'tank full';
      if (r.out.rations && s.rations >= st.habCap - 0.5) return 'pantry full';
      if (r.out.hull && s.hull >= st.hullMax - 0.5) return 'hull whole';
      const item = Object.keys(r.out)[0];
      if (C.RES[item] && !C.RES[item].special && free() < r.out[item] && !landedBase()) return 'hold full';
      if (dry) return '';
      g.craft(id, 5);        // up to 5 batches, as the panel's "×5" button
      return '';
    },

    build(type, dry, res) {
      if (g.state !== 'surface') return 'not landed';
      const def = C.BUILDINGS[type], base = g.colony.base(g.landed);
      if (type === 'hub' && base && base.buildings.some(b => b.type === 'hub')) return 'already has a hub';
      if (type !== 'hub' && !base) return 'found a base hub first';
      if (type !== 'hub' && type !== 'extractor' && g.colony.has(g.landed, type)) return 'already built here';
      if (!canAfford(def.cost)) return 'not enough materials';
      const sv = g.surface;
      let deps = [];
      if (type === 'extractor') {
        const used = new Set((base?.buildings || []).filter(b => b.type === 'extractor').map(b => b.dep));
        deps = sv.deposits.filter(d => d.obj && d.type === res && !used.has(d.idx));
        if (!deps.length) return `no free ${res} deposit`;
      }
      if (dry) return '';
      const start = sv.pu.clone();
      g.startBuild(type);
      let ok = false;
      const tries = type === 'extractor'
        ? deps.sort((a, b) => a.u.angleTo(start) - b.u.angleTo(start)).slice(0, 6).map(d => () => {
          const toward = start.clone().sub(d.u); if (toward.lengthSq() < 1e-9) toward.set(1, 0, 0); toward.normalize();
          sv.pu.copy(d.u).addScaledVector(toward, 6 / sv.Rs).normalize();
          sv.pf.copy(d.u).sub(sv.pu).normalize(); sv.reorth();
        })
        : Array.from({ length: 40 }, (_, i) => () => {
          // spots spiralling out from the landing pad
          const a = i * 2.4, r = (12 + i * 1.5) / sv.Rs;
          sv.pu.set(Math.cos(a) * r, 1, Math.sin(a) * r).normalize();
          sv.pf.set(-Math.sin(a), 0, Math.cos(a)); sv.reorth();
        });
      for (const t of tries) {
        t();
        const pl = sv.updatePlacement();
        if (pl && pl.ok && (type !== 'extractor' || (pl.dep && pl.dep.type === res))) { g.confirmPlace(); ok = true; break; }
      }
      if (!ok) { sv.stopPlacing(); g.placing = null; sv.pu.copy(start); sv.reorth(); return 'no room to build'; }
      pass(sv.pu.angleTo(start) * sv.Rs / RUN + 1);    // walk there + an hour or so of building
      return '';
    },

    install(key, dry) {
      if (g.state !== 'surface') return 'not landed';
      const next = C.MODULES[key].levels[g.ship.modules[key] + 1];
      if (!next) return 'fully upgraded';
      if (!canAfford(next.cost)) return 'not enough materials';
      if (dry) return '';
      g.install(key);
      return '';
    },

    load(_, dry) {
      const base = landedBase();
      if (!base) return 'no base here';
      if (free() < 1 || !Object.values(base.storage).some(v => v >= 1)) return 'nothing to load';
      if (!dry) g.moveAll(true);
      return '';
    },

    store(_, dry) {
      if (!landedBase()) return 'no base here';
      if (cargoUsed(g.ship) < 0.5) return 'hold empty';
      if (!dry) g.moveAll(false);
      return '';
    },

    wait(days, dry) {
      if (!dry) pass(days);
      return '';
    },

    // the final scenario: set off for Earth (ends the episode). Allowed once the game's own
    // planner says the ship would make it, as a player would see on the star map.
    launch(_, dry) {
      if (where() !== 'harbor' || g.state !== 'surface') return 'launch from Harbor';
      return '';
    },

    // send a robot probe ahead to a rogue world: it builds a depot that fills with fuel and rations
    probe(id, dry) {
      if ((g.ship.cargo.probe || 0) < 1) return 'no probe in the hold';
      if (g.colony.depots[id] || g.colony.probes.some(p => p.target === id)) return 'a probe is already there';
      if (!dry) g.sendProbe(BODY[id]);
      return '';
    },

    travel(id, dry) {
      const here = where();
      if (id === here) return 'already here';
      const tr = travelCost(here, id);
      if (!tr) return 'out of range';
      const b = BODY[id];
      if (b.kind === 'giant' && !g.st.scoop) return 'gas giant: needs a gas scoop';
      if (b.kind === 'giant' && free() < 1) return 'hold full';
      if (tr.fuel > g.ship.fuel) return `needs ${Math.ceil(tr.fuel)} fuel`;
      if (dry) return '';
      g.ship.fuel -= tr.fuel;
      g.stats.launches++;
      g.surface.leave();
      g.atGiant = null;
      g.state = 'flight';                 // in transit: the deep-space rules of lifeTick apply
      g.landed = null;
      const A = BODY[here];
      if (A.sys !== b.sys) pass(tr.days, [A.sys.cx, A.sys.cz, b.sys.cx, b.sys.cz]);   // between the stars
      else pass(tr.days);
      if (g.state === 'dead') return '';
      if (b.landable) { g.land(b, true); return ''; }
      return scoop(b);
    },
  };

  // where the ship is: a world's id (landed), or the gas giant it is circling
  function where() {
    if (g.state === 'surface') return g.landed;
    return g.atGiant || null;
  }

  // circle in a giant's helium layer and let the game's own scoop fill the hold
  function scoop(b) {
    g.enterFlight();
    g.atGiant = b.id;
    HW.bodyPos(b, g.t, P); HW.bodyVel(b, g.t, V);
    const s = g.ship, r = b.R * SCOOP_R, v = Math.sqrt(b.GM / r);
    s.x = P[0] + r; s.z = P[1]; s.vx = V[0]; s.vz = V[1] + v; s.heading = Math.PI / 2;
    g.warpIdx = 1;                       // 4x, the most the game allows near a world
    const t0 = g.t;
    while (g.state === 'flight' && free() > 0.05 && g.t - t0 < 40) {
      g.input.down.clear();
      window.RL._frame(false);
    }
    g.warpIdx = 0;
    return g.state === 'flight' ? '' : 'lost in the clouds';
  }

  // ------------------------------------------------------------ travel: fuel and time
  // Stand-in for the flight skill (trained separately): a Hohmann transfer between the two
  // orbits, plus the launch to orbit, the escape and capture burns, and the landing. Fuel
  // follows the rocket equation for the ship's current mass, +15% for imperfect piloting.
  const MARGIN = 1.15;
  function hohmann(r1, r2, mu) {
    const a = (r1 + r2) / 2;
    const v1 = Math.sqrt(mu / r1), v2 = Math.sqrt(mu / r2);
    return { dv1: Math.abs(v1 * (Math.sqrt(r2 / a) - 1)), dv2: Math.abs(v2 * (1 - Math.sqrt(r1 / a))), days: Math.PI * Math.sqrt(a ** 3 / mu) };
  }
  const parkR = (b) => {
    const hill = b.parent && b.parent.GM ? b.orbitR * Math.cbrt(b.GM / (3 * b.parent.GM)) : Infinity;
    return b.R * Math.min(2, Math.max(1.3, 0.5 * hill / b.R));
  };
  // leaving body b with excess speed vinf: launch (or start from the scoop orbit), then escape
  function depart(b, vinf) {
    const r = b.landable ? parkR(b) : b.R * SCOOP_R;
    const launch = b.landable ? Math.sqrt(b.GM / (b.R * 2)) * 1.35 : 0;
    return launch + Math.max(0, Math.sqrt(vinf * vinf + 2 * b.GM / r) - Math.sqrt(b.GM / r));
  }
  // arriving at b with excess speed vinf: the game's landing (kill speed in the ring, descend),
  // or capture into the helium layer of a gas giant
  function arrive(b, vinf) {
    if (b.landable) return Math.sqrt(vinf * vinf + 2 * b.GM / b.ring) + 0.6 * Math.sqrt(b.GM / b.R);
    const r = b.R * SCOOP_R;
    return Math.sqrt(vinf * vinf + 2 * b.GM / r) - Math.sqrt(b.GM / r);
  }
  const launchDv = (b) => (b.landable ? Math.sqrt(b.GM / (b.R * 2)) * 1.35 : 0);
  const land = (b) => Math.sqrt(2 * b.GM / b.ring) + 0.6 * Math.sqrt(b.GM / b.R);   // fall into the ring, brake, descend
  // a moon is reached through its planet's well: change speed by vinf at the moon's orbit
  // between star systems: coast at CRUISE units/day (a few months across Andara)
  const CRUISE = 50;
  const leaveStar = (p) => { const mu = p.parent.GM, r = p.orbitR; return Math.sqrt(CRUISE * CRUISE + 2 * mu / r) - Math.sqrt(mu / r); };
  const well = (host, r, vinf) => Math.max(0, Math.sqrt(vinf * vinf + 2 * host.GM / r) - Math.sqrt(host.GM / r));
  function travelCost(fromId, toId) {
    const A = BODY[fromId], B = BODY[toId];
    if (!A || !B) return null;
    let dv, days;
    const pa = A.parent.kind === 'star' ? A : A.parent, pb = B.parent.kind === 'star' ? B : B.parent;
    if (A.sys !== B.sys) {
      // to another star system: leave this star with CRUISE to spare, coast, fall into the
      // other star's well. Each end as above: the planet's (or the moon's host's) well.
      const va = leaveStar(pa), vb = leaveStar(pb);
      dv = pa === A ? depart(A, va) : launchDv(A) + well(pa, A.orbitR, va);
      dv += pb === B ? arrive(B, vb) : well(pb, B.orbitR, vb) + land(B);
      days = Math.hypot(B.sys.cx - A.sys.cx, B.sys.cz - A.sys.cz) / CRUISE;
    } else if (B.parent === A || A.parent === B) {
      // moon <-> its own planet: a transfer around the planet
      const host = B.parent === A ? A : B, moon = host === A ? B : A;
      const h = hohmann(host.landable ? parkR(host) : host.R * SCOOP_R, moon.orbitR, host.GM);
      dv = launchDv(A) + h.dv1 + h.dv2 + (B.landable ? land(B) : 0);
      days = h.days;
    } else {
      // around the star. A moon rides along with its planet: its trip starts/ends in that planet's well
      const h = hohmann(pa.orbitR, pb.orbitR, pa.parent.GM);
      dv = pa === A ? depart(A, h.dv1) : launchDv(A) + well(pa, A.orbitR, h.dv1);
      dv += pb === B ? arrive(B, h.dv2) : well(pb, B.orbitR, h.dv2) + land(B);
      days = h.days;
    }
    return { dv: dv * MARGIN, fuel: fuelForDv(dv * MARGIN), days };
  }

  // ------------------------------------------------------------ the goal: the voyage planner
  // Copy of plan() in src/map.js, as npm run check uses it: full tank and pantry, no dose,
  // straight from `from` to `to` (burn half the Δv, keep half to brake).
  function voyage(fromId = 'harbor', toId = 'earth') {
    const st = g.st;
    const A = HW.bodyPos(BODY[fromId], 0, [0, 0]), B = HW.bodyPos(BODY[toId], 0, [0, 0]);
    const D = Math.hypot(B[0] - A[0], B[1] - A[1]);
    const m0 = st.dry + st.tankCap * C.PHYS.fuelMass + st.habCap * C.PHYS.rationMass, m1 = m0 - st.tankCap * C.PHYS.fuelMass;
    const dv = st.ve * Math.log(m0 / m1), cruise = Math.max(1, dv / 2), eta = D / cruise;
    const N = 80, seg = eta / N;
    let rations = st.habCap, dose = 0, minR = rations, voidPath = false;
    for (let i = 0; i < N; i++) {
      const f = (i + 0.5) / N;
      const e = HW.envAt(A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f);
      const drain = e.deep ? C.LIFE.drain * (1 - st.recycle) : 0;
      rations = Math.min(st.habCap, rations + (st.grow - drain) * seg);
      minR = Math.min(minR, rations);
      dose += e.rad * (1 - st.radBlock) * seg;
      if (e.isVoid || e.belt) voidPath = true;
    }
    const warn = st.sensor / cruise;
    const okFood = minR > 0, okRad = dose < 100, okRocks = !voidPath || st.deflPool > 0 || warn >= 3 || cruise < 160;
    return { dv, cruise, eta, rationsEnd: minR, doseEnd: dose, okFood, okRad, okRocks, ok: okFood && okRad && okRocks };
  }

  // The final scenario's arrival estimate: how the voyage home would actually end, not just
  // "would it survive". It starts at Harbor (launch only from there) with a full tank and
  // pantry and no dose (top up and rest first), and tries two routes:
  //   direct:      Harbor → Earth
  //   via depots:  Harbor → each rogue world with a robot depot (online by the time the ship
  //                gets there) → Earth. At a depot: refuel and restock from what it holds,
  //                rest until the dose has healed (at most 60 days).
  // - A careful pilot keeps fuel to land at the end of each leg, plus a reserve for a second
  //   approach: the largest reserve (100 %, 75 %, … 0 % of one landing) for which the trip still
  //   survives. Less fuel to burn → slower cruise → longer trip, more radiation, more food eaten.
  // - Rocks in the Long Dark: clusters met every VOID_ROCKS.meanGap units. A cluster is dodged
  //   unless the warning (sensor range / speed, in days) is short: missed with chance exp(-warning).
  //   A deflector vaporises rocks while its charge lasts; armour softens the rest.
  //   An estimate with expected values: the real flight is random.
  // Arrives = enough fuel to land, food never runs out, dose stays under 100 %.
  const ROCK_MASS = 3.36, ROCK_SIZE = 2.1, ROCKS_PER_CLUSTER = 5;   // averages of the game's loose rocks
  const ROGUES = ['wanderer', 'hollow', 'ember'];
  const REST_MAX = 60;

  // what a rogue world's depot will hold when the ship gets there (null: not online by then)
  function depotAt(id, tArr) {
    const D = C.DEPOT, res = BODY[id].res || {}, d = g.colony.depots[id];
    let built;
    if (d) built = d.at;
    else {
      const p = g.colony.probes.find(p => p.target === id);
      if (!p) return null;
      built = g.t + g.colony.probeEta(p, g.t);
    }
    const online = built + D.build;
    if (tArr < online) return null;
    const from = Math.max(online, g.t), now = d && g.t >= online ? d : { fuel: 0, rations: 0 };
    return { fuel: Math.min(D.fuelCap, now.fuel + (res.ice ? D.fuel : D.fuel * 0.3) * (tArr - from)),
             rations: Math.min(D.rationCap, now.rations + (res.carbon ? D.rations : D.rations * 0.4) * (tArr - from)) };
  }

  function route(stops, reserve) {
    const st = g.st, fm = C.PHYS.fuelMass, rm = C.PHYS.rationMass;
    let fuel = st.tankCap, rations = st.habCap, dose = 0, t = g.t, days = 0, hits = 0, minR = rations, maxDose = 0, slowest = Infinity;
    for (let i = 0; i < stops.length - 1; i++) {
      const Pb = BODY[stops[i]], Qb = BODY[stops[i + 1]];
      const P = HW.bodyPos(Pb, 0, [0, 0]), Q = HW.bodyPos(Qb, 0, [0, 0]);
      const D = Math.hypot(Q[0] - P[0], Q[1] - P[1]);
      const m0 = st.dry + fuel * fm + rations * rm;
      const dv = st.ve * Math.log(m0 / (m0 - fuel * fm));
      const up = i === 0 ? 0 : launchDv(Pb), down = land(Qb);
      const cruise = (dv - up - down * (1 + reserve)) / 2;
      if (cruise < 1) return null;
      fuel -= (m0 - m0 / Math.exp((up + 2 * cruise + down) / st.ve)) / fm;
      const eta = D / cruise, N = 80, seg = eta / N;
      let voidDays = 0;
      for (let k = 0; k < N; k++) {
        const e = HW.envAt(P[0] + (Q[0] - P[0]) * (k + 0.5) / N, P[1] + (Q[1] - P[1]) * (k + 0.5) / N);
        rations = Math.min(st.habCap, rations + (st.grow - (e.deep ? C.LIFE.drain * (1 - st.recycle) : 0)) * seg);
        minR = Math.min(minR, rations);
        dose += e.rad * (1 - st.radBlock) * seg;
        maxDose = Math.max(maxDose, dose);
        if (e.isVoid) voidDays += seg;
      }
      const clusters = voidDays * cruise / C.VOID_ROCKS.meanGap;
      const warn = st.sensor / cruise, gapDays = C.VOID_ROCKS.meanGap / cruise;
      const charge = st.deflPool > 0 ? Math.min(st.deflPool, st.deflRegen * gapDays) : 0;
      const vaporised = Math.min(1, charge / (ROCKS_PER_CLUSTER * 15 * ROCK_SIZE));
      const legHits = clusters * Math.exp(-warn) * (1 - vaporised);
      // one hit can't take more than the whole hull: rocks are a risk to grade, not a certain loss
      hits += legHits * Math.min(1, C.PHYS.rockK * ROCK_MASS * cruise * cruise * (1 - st.armor) / st.hullMax);
      t += eta; days += eta; slowest = Math.min(slowest, cruise);
      if (i < stops.length - 2) {
        // at a depot: refuel, restock, rest (a rogue world in the void: resting still eats)
        const dep = depotAt(Qb.id, t);
        if (dep) { fuel = Math.min(st.tankCap, fuel + dep.fuel); rations = Math.min(st.habCap, rations + dep.rations); }
        const rest = dep ? Math.min(REST_MAX, dose / C.RAD.healBase) : 0;
        dose -= rest * C.RAD.healBase;
        rations = Math.min(st.habCap, rations + (st.grow - C.LIFE.drain * (1 - st.recycle)) * rest);
        minR = Math.min(minR, rations);
        t += rest; days += rest;
      }
    }
    const hullEnd = Math.max(0, st.hullMax * (1 - hits));
    return { ok: minR > 0 && maxDose < 100, reserve, cruise: slowest, eta: days, rationsEnd: minR, doseEnd: maxDose,
             hits, hullEnd, hullMax: st.hullMax };
  }

  function arrival() {
    const H = HW.bodyPos(BODY.harbor, 0, [0, 0]), along = (id) => { const p = HW.bodyPos(BODY[id], 0, [0, 0]); return Math.hypot(p[0] - H[0], p[1] - H[1]); };
    const depots = ROGUES.filter(id => g.colony.depots[id] || g.colony.probes.some(p => p.target === id)).sort((a, b) => along(a) - along(b));
    const routes = [['harbor', 'earth']];
    if (depots.length) routes.push(['harbor', ...depots, 'earth']);
    const out = [];
    for (const stops of routes) {
      let res = null, last = null;
      for (const r of [1, 0.75, 0.5, 0.25, 0]) {
        const t = route(stops, r);
        if (t && t.ok) { res = { arrives: true, ...t }; break; }
        last = t || last;
      }
      res = res || (last ? { arrives: false, ...last }
        : { arrives: false, reserve: 0, cruise: 0, eta: 1e9, rationsEnd: 0, doseEnd: 1e3, hits: 0, hullEnd: 0, hullMax: g.st.hullMax });
      out.push({ via: stops.slice(1, -1), ...res });
    }
    return out;            // the environment picks the route with the better score
  }

  // ------------------------------------------------------------ state + mask
  function econState() {
    const s = g.ship, st = g.st;
    const bases = {}, left = {}, travel = {};
    for (const id of worlds) {
      const b = g.colony.base(id);
      bases[id] = b ? { buildings: b.buildings.map(x => [x.type, x.res || null]), storage: { ...b.storage } } : null;
      const mined = g.surfaces[id]?.mined || {};
      const L = {};
      (survey[id] || []).forEach((d, i) => { const n = mined[i] ?? d.amount; if (n > 0.5) L[d.type] = (L[d.type] || 0) + n; });
      left[id] = L;
      const here = where();
      const tc = here && id !== here ? travelCost(here, id) : null;
      travel[id] = tc ? { fuel: tc.fuel, days: tc.days } : null;
    }
    return {
      t: g.t, mode: g.state, at: where(),
      fuel: s.fuel, tankCap: st.tankCap, hull: s.hull, hullMax: st.hullMax, rations: s.rations, habCap: st.habCap,
      dose: s.dose, cargo: { ...s.cargo }, cargoCap: st.cargoCap, modules: { ...s.modules },
      bases, left, travel, voyage: voyage(), arrival: withArrival ? arrival() : null,
      // robot probes and depots on the rogue worlds: 0 none, 1 probe on its way, 2 depot being built, 3 online
      depots: Object.fromEntries(ROGUES.map(id => {
        const d = g.colony.depots[id];
        if (!d) return [id, { state: g.colony.probes.some(p => p.target === id) ? 1 : 0, fuel: 0, rations: 0 }];
        return [id, { state: g.colony.depotOnline(id, g.t) ? 3 : 2, fuel: d.fuel, rations: d.rations }];
      })),
      stats: { crafted: { ...g.stats.crafted }, built: { ...g.stats.built }, upgrades: g.stats.upgrades },
    };
  }

  const mask = (actions) => actions.map(([k, a, b]) => (g.state === 'dead' ? false : ACT[k](a, true, b) === ''));

  function econAct(action, actions) {
    const [k, a, b] = action;
    const t0 = g.t;
    let why = g.state === 'dead' ? 'dead' : ACT[k](a, false, b);
    show();
    return { ok: why === '', why, days: g.t - t0, state: econState(), mask: mask(actions) };
  }

  // watched browser: draw the result of each action
  // An action can move the astronaut far (walking to a deposit, landing elsewhere). The camera
  // follows smoothly, so snap it first, settle the scene, then draw once: the window draws at
  // most maxFps frames per second, and training runs more actions than that.
  function show() {
    if (window.RL.isFast()) return;
    if (g.state === 'surface' && g.surface.scene) {
      g.surface.camPos = null; g.surface.camUp.copy(g.surface.pu);
      for (let i = 0; i < 12; i++) g.surface.update(g, 0.05, g.input, { frozen: true });
    }
    g.ui.updateCommon && g.ui.updateCommon();
    window.RL._draw();
  }

  Object.assign(window.RL, { econSetup, econReset, econAct, econState, econMask: mask, voyage, arrival });
})();
