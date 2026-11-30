/* Pixel-art assets and an animated Minecraft-style rig for the 3-D spectator.
 *
 * Everything here is generated at runtime from <canvas> pixel art, so the page
 * stays offline: no image downloads, no atlases to ship. Textures use
 * NearestFilter so they read as crisp blocks instead of blurry gradients.
 *
 * The rig follows Minecraft's proportions (head 8x8x8 "pixels", body 8x12x4,
 * limbs 4x12x4) and is animated from joint pivots, which is what a box capsule
 * cannot do: arms swing from the shoulder, legs from the hip.
 */

import * as THREE from 'three';

// ------------------------------------------------------------------ pixel art
const PX = 8;                       // canvas pixels per "skin pixel"

const PAL_ALEX = {
  hair: '#b5541f', hairLight: '#d0692c', shirt: '#3f9e46', shirtDark: '#2f7c36',
  shirtLight: '#57b85e', pants: '#6b4b2a', pantsDark: '#54391f',
};

const PAL = {
  skin: '#e0ac85', skinShade: '#c98f68', skinDark: '#a97650',
  hair: '#3b2a18', hairLight: '#523a24',
  eyeWhite: '#f2f6fb', iris: '#3b4f86', brow: '#241708', mouth: '#6d4436',
  shirt: '#22a0a0', shirtDark: '#1a8383', shirtLight: '#39b8b8',
  pants: '#3d3d9c', pantsDark: '#31317e',
  shoe: '#5a5a5a', shoeDark: '#424242',
  grass: ['#5a9a45', '#4f8a3c', '#67a851', '#456f33'],
  dirt: ['#8b6540', '#7a5738', '#9b7349', '#6d4c31'],
  stone: ['#8f8f96', '#7d7d84', '#a2a2a9', '#6f6f76'],
  obsidian: ['#241d33', '#2f2745', '#3b3160', '#191325'],
  water: ['#2f6fc4', '#3c81d8', '#2860ad', '#4f97ea'],
  wood: ['#8a6134', '#9b6f3d', '#774f28'],
  crystal: ['#d94ff0', '#b93ada', '#f07dff'],
  web: ['#dfe7f0', '#c7d0dc'],
};

// deterministic noise so the arena looks the same on every reload
function rnd(seed, i) {
  let h = (seed * 374761393 + i * 668265263) | 0;
  h = (h ^ (h >>> 13)) * 1274126177;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

// Textures are drawn in skin pixels and blown up by PX, so every face keeps the
// exact aspect ratio of the Minecraft face it belongs to (8x12 body, 4x12 limb).
function canvasOf(w, h = w) {
  const c = document.createElement('canvas');
  c.width = w * PX;
  c.height = h * PX;
  const g = c.getContext('2d');
  if (g) g.imageSmoothingEnabled = false;
  return { c, g, w, h };
}

function texOf(w, h, draw, { repeat = 0 } = {}) {
  if (typeof h === 'function') { draw = h; h = w; }
  const { c, g } = canvasOf(w, h);
  if (g) draw(g);
  const t = new THREE.CanvasTexture(c);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestMipmapNearestFilter;
  t.colorSpace = THREE.SRGBColorSpace;
  t.generateMipmaps = true;
  if (repeat) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repeat, repeat);
  }
  return t;
}

const dot = (g, x, y, s, color) => { g.fillStyle = color; g.fillRect(x * s, y * s, s, s); };

// --- terrain ---------------------------------------------------------------
function noiseTex(colors, seed, size = 16, extra) {
  return texOf(size, (g) => {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const r = rnd(seed, y * size + x);
        dot(g, x, y, PX, colors[Math.floor(r * colors.length)]);
      }
    }
    if (extra) extra(g);
  }, { repeat: 1 });
}

const TEX = {};

TEX.grassTop = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const r = rnd(11, y * 16 + x);
      dot(g, x, y, PX, PAL.grass[Math.floor(r * PAL.grass.length)]);
    }
  }
  // a few blades
  for (let i = 0; i < 12; i++) {
    const x = Math.floor(rnd(12, i) * 16), y = Math.floor(rnd(13, i) * 16);
    dot(g, x, y, PX, '#7cbf5e');
  }
});

TEX.dirt = noiseTex(PAL.dirt, 21);
TEX.grassSide = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const r = rnd(31, y * 16 + x);
      dot(g, x, y, PX, PAL.dirt[Math.floor(r * PAL.dirt.length)]);
    }
  }
  for (let x = 0; x < 16; x++) {
    const h = 2 + Math.floor(rnd(32, x) * 3);
    for (let y = 0; y < h; y++) {
      dot(g, x, y, PX, PAL.grass[Math.floor(rnd(33, x * 7 + y) * PAL.grass.length)]);
    }
  }
});
TEX.stone = noiseTex(PAL.stone, 41);
TEX.obsidian = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const r = rnd(51, y * 16 + x);
      dot(g, x, y, PX, PAL.obsidian[Math.floor(r * PAL.obsidian.length)]);
    }
  }
  for (let i = 0; i < 6; i++) dot(g, Math.floor(rnd(52, i) * 16), Math.floor(rnd(53, i) * 16), 1, '#6b5aa8');
});
TEX.water = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const r = rnd(61, y * 16 + x);
      dot(g, x, y, PX, PAL.water[Math.floor(r * PAL.water.length)]);
    }
  }
});
TEX.wood = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) dot(g, x, y, PX, PAL.wood[Math.floor(rnd(71, y * 16 + x) * 3)]);
  }
  for (let y = 3; y < 16; y += 4) for (let x = 0; x < 16; x++) dot(g, x, y, PX, '#5f3f1f');
});
TEX.crystal = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) dot(g, x, y, PX, PAL.crystal[Math.floor(rnd(81, y * 16 + x) * 3)]);
  }
});
TEX.web = texOf(16, (g) => {
  g.clearRect(0, 0, 16 * PX, 16 * PX);
  g.strokeStyle = PAL.web[0];
  g.lineWidth = PX * 0.6;
  for (let i = 0; i < 8; i++) {
    g.beginPath();
    g.moveTo(8 * PX, 8 * PX);
    g.lineTo(rnd(91, i) * 16 * PX, rnd(92, i) * 16 * PX);
    g.stroke();
  }
  g.beginPath(); g.arc(8 * PX, 8 * PX, 6 * PX, 0, Math.PI * 2); g.stroke();
});
TEX.planks = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) dot(g, x, y, PX, PAL.wood[Math.floor(rnd(101, Math.floor(y / 4) * 16 + x) * 3)]);
  }
  for (let y = 0; y < 16; y += 4) for (let x = 0; x < 16; x++) dot(g, x, y, PX, '#4c3318');
});

// --- Steve -----------------------------------------------------------------
const lam = (map, extra = {}) => new THREE.MeshLambertMaterial({ map, ...extra });
// head: 8x8 on every face, face texture carries the whole character
function headMats(p = PAL) {
  const face = texOf(8, 8, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, PAL.skin);
    for (let x = 0; x < 8; x++) { dot(g, x, 0, PX, p.hair); dot(g, x, 1, PX, p.hair); }
    for (let y = 0; y < 3; y++) { dot(g, 0, y, PX, p.hair); dot(g, 7, y, PX, p.hair); }
    dot(g, 1, 2, PX, p.hairLight); dot(g, 2, 2, PX, p.hair);
    dot(g, 1, 3, PX, PAL.brow); dot(g, 2, 3, PX, PAL.brow);
    dot(g, 5, 3, PX, PAL.brow); dot(g, 6, 3, PX, PAL.brow);
    dot(g, 1, 4, PX, PAL.eyeWhite); dot(g, 2, 4, PX, PAL.iris);
    dot(g, 5, 4, PX, PAL.iris); dot(g, 6, 4, PX, PAL.eyeWhite);
    dot(g, 3, 5, PX, PAL.skinShade); dot(g, 4, 5, PX, PAL.skinShade);
    dot(g, 3, 6, PX, PAL.mouth); dot(g, 4, 6, PX, PAL.mouth);
    dot(g, 2, 7, PX, PAL.skinShade); dot(g, 5, 7, PX, PAL.skinShade);
  });
  const side = (flip) => texOf(8, 8, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, PAL.skin);
    for (let x = 0; x < 8; x++) { dot(g, x, 0, PX, p.hair); dot(g, x, 1, PX, p.hair); }
    for (let y = 0; y < 3; y++) dot(g, flip ? 7 : 0, y, PX, p.hair);
    dot(g, flip ? 5 : 2, 4, PX, PAL.skinShade);
    dot(g, flip ? 5 : 2, 5, PX, PAL.skinShade);
    dot(g, flip ? 4 : 3, 4, PX, PAL.skinDark);
  });
  const back = texOf(8, 8, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, PAL.skin);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, p.hair);
    for (let i = 0; i < 7; i++) dot(g, Math.floor(rnd(111, i) * 8), 4, PX, p.hair);
  });
  const top = texOf(8, 8, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, p.hair);
    for (let i = 0; i < 10; i++) dot(g, Math.floor(rnd(121, i) * 8), Math.floor(rnd(122, i) * 8), PX, p.hairLight);
  });
  const bottom = texOf(8, 8, (g) => {
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, PAL.skinShade);
    for (let y = 2; y < 6; y++) for (let x = 2; x < 6; x++) dot(g, x, y, PX, PAL.skinDark);
  });
  return [lam(side(false)), lam(side(true)), lam(top), lam(bottom), lam(face), lam(back)];
}

// torso: 8x12 front/back, 4x12 sides, 8x4 top/bottom
function torsoMats(p = PAL) {
  const front = texOf(8, 12, (g) => {
    for (let y = 0; y < 12; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, p.shirt);
    dot(g, 3, 0, PX, PAL.skin); dot(g, 4, 0, PX, PAL.skin);
    dot(g, 3, 1, PX, PAL.skinShade); dot(g, 4, 1, PX, PAL.skinShade);
    for (let y = 2; y < 11; y += 3) { dot(g, 1, y, PX, p.shirtDark); dot(g, 6, y, PX, p.shirtDark); }
    for (let y = 3; y < 10; y += 4) { dot(g, 2, y, PX, p.shirtLight); dot(g, 5, y, PX, p.shirtLight); }
    for (let x = 0; x < 8; x++) dot(g, x, 11, PX, p.pantsDark);
  });
  const back = texOf(8, 12, (g) => {
    for (let y = 0; y < 12; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, p.shirt);
    for (let y = 0; y < 2; y++) for (let x = 2; x < 6; x++) dot(g, x, y, PX, PAL.skinShade);
    for (let x = 0; x < 8; x++) dot(g, x, 11, PX, p.pantsDark);
    for (let i = 0; i < 6; i++) dot(g, Math.floor(rnd(131, i) * 8), 3 + Math.floor(rnd(132, i) * 6), PX, p.shirtDark);
  });
  const side = texOf(4, 12, (g) => {
    for (let y = 0; y < 12; y++) for (let x = 0; x < 4; x++) dot(g, x, y, PX, p.shirt);
    for (let y = 0; y < 12; y++) dot(g, 0, y, PX, p.shirtDark);
    for (let x = 0; x < 4; x++) dot(g, x, 11, PX, p.pantsDark);
  });
  const top = texOf(8, 4, (g) => {
    for (let y = 0; y < 4; y++) for (let x = 0; x < 8; x++) dot(g, x, y, PX, p.shirt);
    for (let y = 1; y < 3; y++) for (let x = 3; x < 5; x++) dot(g, x, y, PX, PAL.skinShade);
  });
  return [lam(side), lam(side), lam(top), lam(top), lam(front), lam(back)];
}

// limb: 4x12 on the four sides, 4x4 caps
function limbMats(kind, p = PAL) {
  const fabric = kind === 'arm' ? p.shirt : p.pants;
  const sleeve = kind === 'arm' ? p.shirtDark : p.pantsDark;
  const side = texOf(4, 12, (g) => {
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < 4; x++) {
        let col = fabric;
        if (kind === 'arm' && y >= 9) col = y === 11 ? PAL.skinShade : PAL.skin;
        if (kind === 'leg' && y >= 10) col = y === 11 ? PAL.shoeDark : PAL.shoe;
        dot(g, x, y, PX, col);
      }
    }
    if (kind === 'arm') for (let x = 0; x < 4; x++) dot(g, x, 9, PX, sleeve);
  });
  const cap = texOf(4, 4, (g) => {
    const col = kind === 'arm' ? sleeve : p.pantsDark;
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) dot(g, x, y, PX, col);
  });
  return [lam(side), lam(side), lam(cap), lam(cap), lam(side), lam(side)];
}

// armour plating, tinted per tier by the material colour
TEX.armorPlate = texOf(16, (g) => {
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const r = rnd(141, y * 16 + x);
      dot(g, x, y, PX, r > 0.75 ? '#ffffff' : r > 0.4 ? '#dedede' : '#b9b9b9');
    }
  }
  for (let x = 0; x < 16; x++) dot(g, x, 0, PX, '#f2f2f2');
});

function armourMat(tint) {
  return new THREE.MeshLambertMaterial({ map: TEX.armorPlate, color: tint });
}

// ------------------------------------------------------------------ rig
// Minecraft proportions measured in "skin pixels" scaled to blocks: the model is
// 32 px tall (2 blocks). Feet sit at y=0, hips at LEG_H, shoulders at LEG_H+BODY_H.
const HEAD = 0.5, BODY_W = 0.5, BODY_H = 0.75, BODY_D = 0.25;
const LIMB = 0.25, ARM_H = 0.75, LEG_H = 0.75;
const HIP = LEG_H, SHOULDER = LEG_H + BODY_H, TOP = SHOULDER + HEAD;

function boxMesh(w, h, d, mats) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mats);
  m.castShadow = true;
  return m;
}

// ---- weapons: one builder per family, all fake-blocky like Minecraft items
const WEAPON_KIND = {
  stick_kb: 'stick', wooden_shovel: 'shovel', golden_hoe: 'hoe', stone_sword: 'sword',
  iron_pickaxe: 'pickaxe', iron_sword: 'sword', iron_axe: 'axe', diamond_sword: 'sword',
  trident: 'trident', diamond_axe: 'axe', netherite_sword_fire: 'sword',
  netherite_axe_sharp: 'axe',
};
const WEAPON_TINT = {
  wooden_shovel: 0x9a7040, golden_hoe: 0xe8c25a, stone_sword: 0x9a9a9a,
  iron_pickaxe: 0xd6dbe2, iron_sword: 0xe2e7ee, iron_axe: 0xe2e7ee,
  diamond_sword: 0x63d9c8, diamond_axe: 0x63d9c8, trident: 0x3aa7b8,
  netherite_sword_fire: 0x6b4a63, netherite_axe_sharp: 0x6b4a63, stick_kb: 0x8a6134,
};

function buildWeapon(name) {
  const g = new THREE.Group();
  const kind = WEAPON_KIND[name] || 'sword';
  const tint = WEAPON_TINT[name] ?? 0xd8dde4;
  const metal = new THREE.MeshLambertMaterial({ color: tint });
  const wood = new THREE.MeshLambertMaterial({ map: TEX.wood });
  const edge = new THREE.MeshLambertMaterial({
    color: tint, emissive: name === 'netherite_sword_fire' ? 0x6a2010 : 0x000000,
    emissiveIntensity: 1.2,
  });

  const handle = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.34, 0.055), wood);
  handle.position.y = 0.17;
  g.add(handle);

  if (kind === 'sword') {
    const guard = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.05, 0.05), edge);
    guard.position.y = 0.34;
    g.add(guard);
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.62, 0.03), metal);
    blade.position.y = 0.68;
    g.add(blade);
    const tip = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.08, 0.03), edge);
    tip.position.y = 1.0;
    g.add(tip);
  } else if (kind === 'axe') {
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.3, 0.34), metal);
    head.position.set(0, 0.44, 0.13);
    g.add(head);
    const bit = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.34, 0.07), edge);
    bit.position.set(0, 0.44, 0.3);
    g.add(bit);
  } else if (kind === 'pickaxe') {
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.1, 0.46), metal);
    head.position.set(0, 0.44, 0.0);
    head.rotation.x = 0.15;
    g.add(head);
    for (const s of [-1, 1]) {
      const prong = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.16, 0.1), edge);
      prong.position.set(0, 0.4, s * 0.23);
      prong.rotation.x = s * 0.7;
      g.add(prong);
    }
  } else if (kind === 'shovel') {
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.22, 0.04), metal);
    blade.position.y = 0.46;
    g.add(blade);
  } else if (kind === 'hoe') {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 0.2), metal);
    arm.position.set(0, 0.42, 0.08);
    g.add(arm);
    const blade = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.16, 0.06), edge);
    blade.position.set(0, 0.36, 0.18);
    g.add(blade);
  } else if (kind === 'trident') {
    const shaft = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.95, 0.05), metal);
    shaft.position.y = 0.55;
    g.add(shaft);
    for (const s of [-1, 0, 1]) {
      const prong = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.24, 0.04), edge);
      prong.position.set(s * 0.07, 1.05, 0);
      prong.rotation.z = s * 0.25;
      g.add(prong);
    }
  } else {
    const stick = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.7, 0.05), wood);
    stick.position.y = 0.35;
    g.add(stick);
  }
  g.scale.setScalar(1.35);
  g.traverse((o) => { if (o.isMesh) o.castShadow = true; });
  return g;
}

// ---- fighter ---------------------------------------------------------------
export function buildFighter(kind) {
  const p = kind === 'enemy' ? Object.assign({}, PAL, PAL_ALEX) : PAL;
  const group = new THREE.Group();
  const pivot = new THREE.Group();     // turns the whole fighter around the feet
  group.add(pivot);
  const body = new THREE.Group();
  pivot.add(body);

  const headPivot = new THREE.Group();
  headPivot.position.y = SHOULDER + HEAD / 2;
  body.add(headPivot);
  const head = boxMesh(HEAD, HEAD, HEAD, headMats(p));
  headPivot.add(head);

  const torso = boxMesh(BODY_W, BODY_H, BODY_D, torsoMats(p));
  torso.position.y = SHOULDER - BODY_H / 2;
  body.add(torso);

  const arms = {};
  for (const side of ['left', 'right']) {
    const sign = side === 'right' ? 1 : -1;
    const pivot = new THREE.Group();
    pivot.position.set(sign * (BODY_W / 2 + LIMB / 2), SHOULDER, 0);
    const limb = boxMesh(LIMB, ARM_H, LIMB, limbMats('arm', p));
    limb.position.y = -ARM_H / 2;
    pivot.add(limb);
    body.add(pivot);
    arms[side] = { pivot, limb };
  }
  // weapon hangs from the right hand, shield from the left
  const weaponMount = new THREE.Group();
  weaponMount.position.set(0, -ARM_H + 0.08, 0.02);
  weaponMount.rotation.x = -0.15;
  arms.right.pivot.add(weaponMount);

  const shield = new THREE.Group();
  const shieldPlate = boxMesh(0.08, 0.5, 0.42, new THREE.MeshLambertMaterial({ map: TEX.planks }));
  const shieldFace = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.1, 0.34),
    new THREE.MeshLambertMaterial({ color: 0x9a9a9a }));
  shieldFace.position.x = 0.06;
  shield.add(shieldPlate, shieldFace);
  shield.position.set(0, -ARM_H + 0.22, 0.12);
  shield.visible = false;
  arms.left.pivot.add(shield);

  const legs = {};
  for (const side of ['left', 'right']) {
    const sign = side === 'right' ? 1 : -1;
    const pivot = new THREE.Group();
    pivot.position.set(sign * (LIMB / 2 + 0.01), HIP, 0);
    const limb = boxMesh(LIMB, LEG_H, LIMB, limbMats('leg', p));
    limb.position.y = -LEG_H / 2;
    pivot.add(limb);
    body.add(pivot);
    legs[side] = { pivot, limb };
  }

  // ---- armour overlays (hidden when the fighter has no armour)
  const armourGroup = new THREE.Group();
  armourGroup.position.y = HIP;
  body.add(armourGroup);
  // helmet: crown + side flaps, so the face texture stays visible underneath
  const helm = new THREE.Group();
  const crown = boxMesh(HEAD * 1.1, HEAD * 0.34, HEAD * 1.1, armourMat(0xc9d1da));
  crown.position.y = HEAD * 0.36;
  helm.add(crown);
  for (const sign of [-1, 1]) {
    const flap = boxMesh(HEAD * 0.12, HEAD * 0.5, HEAD * 0.9, armourMat(0xc9d1da));
    flap.position.set(sign * HEAD * 0.54, HEAD * 0.08, -HEAD * 0.04);
    helm.add(flap);
  }
  const brim = boxMesh(HEAD * 1.12, HEAD * 0.1, HEAD * 1.12, armourMat(0xc9d1da));
  brim.position.y = HEAD * 0.2;
  helm.add(brim);
  headPivot.add(helm);
  const chest = boxMesh(BODY_W * 1.05, BODY_H * 0.72, BODY_D * 1.3, armourMat(0xc9d1da));
  chest.position.y = BODY_H * 0.62;
  armourGroup.add(chest);
  const legsArm = boxMesh(BODY_W * 1.06, 0.2, BODY_D * 1.45, armourMat(0xc9d1da));
  legsArm.position.y = BODY_H * 0.2;
  armourGroup.add(legsArm);
  const boots = [];
  for (const side of ['left', 'right']) {
    const b = boxMesh(LIMB * 1.16, 0.16, LIMB * 1.16, armourMat(0xc9d1da));
    b.position.y = -LEG_H + 0.1;
    legs[side].pivot.add(b);
    boots.push(b);
  }
  const armourMeshes = [helm, chest, legsArm, ...boots];

  // ---- shield/cage/aura/shadow/ring/labels
  // Obsidian blast cage. It used to be four translucent purple slabs that read as an
  // unexplained box, so it is now actual obsidian: dark blocky bars with a bright
  // edge glow, plus corner posts, which makes it legible as a structure.
  const cage = new THREE.Group();
  const cageMat = new THREE.MeshLambertMaterial({
    map: TEX.obsidian, transparent: true, opacity: 0.82,
    emissive: 0x3a2470, emissiveIntensity: 0.55,
  });
  const barGeo = new THREE.BoxGeometry(0.22, 1.05, 0.22);
  for (const [x, z] of [[-0.62, -0.62], [0.62, -0.62], [-0.62, 0.62], [0.62, 0.62]]) {
    for (let k = 0; k < 2; k++) {
      const bar = new THREE.Mesh(barGeo, cageMat);
      bar.position.set(x, 0.55 + k * 1.02, z);
      bar.rotation.y = Math.PI / 4;
      bar.castShadow = true;
      cage.add(bar);
    }
  }
  const topPlate = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.16, 1.5), cageMat);
  topPlate.position.y = 2.1;
  cage.add(topPlate);
  for (const [x, z, w, d] of [[0, 0.68, 1.5, 0.1], [0, -0.68, 1.5, 0.1],
                              [0.68, 0, 0.1, 1.5], [-0.68, 0, 0.1, 1.5]]) {
    const pane = new THREE.Mesh(new THREE.BoxGeometry(w, 1.5, d), cageMat);
    pane.position.set(x, 1.0, z);
    cage.add(pane);
  }
  cage.visible = false;
  pivot.add(cage);

  // Buff aura: it used to be a translucent sphere swallowed by the torso, which
  // looked like a rendering bug. A flat mist ring plus a soft crown reads as
  // "buffed" without hiding the model.
  const aura = new THREE.Group();
  const mist = new THREE.Mesh(new THREE.CircleGeometry(0.7, 24),
    new THREE.MeshBasicMaterial({ color: 0xffc24a, transparent: true, opacity: 0.22,
      depthWrite: false }));
  mist.rotation.x = -Math.PI / 2;
  mist.position.y = 0.06;
  aura.add(mist);
  const buffRing = new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.03, 6, 24),
    new THREE.MeshBasicMaterial({ color: 0xffd166, transparent: true, opacity: 0.85 }));
  buffRing.rotation.x = Math.PI / 2;
  buffRing.position.y = 0.35;
  aura.add(buffRing);
  aura.visible = false;
  pivot.add(aura);

  const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.42, 20),
    new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.3 }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.02;
  group.add(shadow);

  // team ring on the ground: lets you tell the two Steves apart from above
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.38, 0.5, 24),
    new THREE.MeshBasicMaterial({
      color: kind === 'ai' ? 0x4fd1ff : 0xff6b6b, transparent: true, opacity: 0.85,
      side: THREE.DoubleSide,
    }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.03;
  group.add(ring);

  return {
    group, pivot, body, headPivot, head, torso, arms, legs, shield, weaponMount,
    armourGroup, armourMeshes, cage, aura, shadow, ring,
    weapon: null, weaponName: '',
    anim: {
      phase: Math.random() * 6.28, swing: 0, hurt: 0, block: 0, jump: 0,
      dead: 0, stride: 0, lean: 0,
    },
  };
}

export function setWeapon(f, name) {
  if (f.weaponName === name) return;
  f.weaponName = name;
  if (f.weapon) f.weaponMount.remove(f.weapon);
  f.weapon = buildWeapon(name);
  f.weaponMount.add(f.weapon);
}

const TIER_COLOR = [null, 0x8b5a2b, 0xe8c25a, 0xc9d1da, 0x5be0d0];
export function setArmour(f, reduction) {
  // reduction mirrors ARMOR_TIERS: 0, .16, .36, .56, .72
  let tier = 0;
  if (reduction > 0.6) tier = 4;
  else if (reduction > 0.45) tier = 3;
  else if (reduction > 0.25) tier = 2;
  else if (reduction > 0.05) tier = 1;
  const show = tier > 0;
  const parts = [];
  for (const o of f.armourMeshes) {
    o.visible = show;
    o.traverse((c) => { if (c.isMesh) parts.push(c); });
  }
  if (!show) return tier;
  const col = TIER_COLOR[tier];
  for (const m of parts) {
    if (!m.material.userData.tier || m.material.userData.tier !== tier) {
      m.material = armourMat(col);
      m.material.userData.tier = tier;
    }
  }
  return tier;
}

// ------------------------------------------------------------------ animation
const ease = (t) => t * t * (3 - 2 * t);

/**
 * Pose a fighter for this frame.
 * st = { moving, speed, blocking, attacking, hurt, dead, jumping, clock }
 * All rotations are driven from joint pivots so the limbs actually articulate.
 */
export function poseFighter(f, dt, st) {
  const a = f.anim;
  a.phase += dt * (st.moving ? 3.2 + st.speed * 6.5 : 1.6);
  a.stride += ((st.moving ? Math.min(1, 0.35 + st.speed * 2) : 0) - a.stride) * Math.min(1, dt * 8);
  a.swing = Math.max(0, a.swing - dt * 3.4);
  a.hurt = Math.max(0, a.hurt - dt * 3.2);
  a.block += ((st.blocking ? 1 : 0) - a.block) * Math.min(1, dt * 12);
  a.dead += ((st.dead ? 1 : 0) - a.dead) * Math.min(1, dt * 4);
  a.lean += ((st.attacking ? 1 : 0) - a.lean) * Math.min(1, dt * 10);

  const w = a.stride;
  const s = Math.sin(a.phase);
  const s2 = Math.sin(a.phase + Math.PI);

  // legs alternate; when idle they settle
  f.legs.left.pivot.rotation.x = s * 0.75 * w;
  f.legs.right.pivot.rotation.x = s2 * 0.75 * w;
  f.legs.left.pivot.rotation.z = Math.sin(a.phase * 0.5) * 0.02 * w;
  f.legs.right.pivot.rotation.z = -Math.sin(a.phase * 0.5) * 0.02 * w;

  // arms counter-swing; the shield arm locks in front when blocking
  // swing: wind up, then a fast chop. `a.swing` runs 1 -> 0 over ~0.3 s.
  const t = 1 - a.swing;                            // 0 at the start, 1 at the end
  const swingCurve = a.swing > 0
    ? (t < 0.35 ? -0.55 * Math.sin(t / 0.35 * Math.PI)      // wind up behind the head
                : Math.sin((t - 0.35) / 0.65 * Math.PI))     // chop forward
    : 0;
  const attackPose = swingCurve * 2.1;
  const blockPose = -1.15 * a.block;
  f.arms.right.pivot.rotation.x = s2 * 0.55 * w - attackPose - a.lean * 0.25;
  f.arms.right.pivot.rotation.z = 0.06 + Math.max(0, attackPose) * 0.25;
  f.arms.left.pivot.rotation.x = s * 0.55 * w + blockPose;
  f.arms.left.pivot.rotation.z = -0.06 - a.block * 0.55;
  f.arms.left.pivot.rotation.y = a.block * 0.35;

  // torso lean into the swing, head follows the target
  f.body.rotation.y = a.lean * 0.16 - a.block * 0.18;
  f.body.rotation.z = Math.sin(a.phase) * 0.02 * w - a.hurt * 0.12;
  f.headPivot.rotation.x = -0.05 + a.hurt * 0.35 - a.lean * 0.1;
  f.headPivot.rotation.z = a.hurt * 0.25;

  // bob while walking, slight crouch on landing
  const bob = Math.abs(Math.sin(a.phase)) * 0.05 * w;
  f.body.position.y = bob;

  // blocking hides the weapon behind the shield a little
  if (f.weapon) f.weapon.visible = a.block < 0.5;
  f.shield.visible = a.block > 0.15;
  f.shield.rotation.x = -0.2 - a.block * 0.5;

  // hit reaction: recoil lives on the body, the group keeps the movement facing
  f.body.position.x = -a.hurt * 0.06;
  f.body.rotation.x = a.hurt * 0.12;
  f.ring.material.opacity = 0.55 + 0.45 * Math.abs(Math.sin(st.clock * 3));

  // death: tip over around the feet. pivot lives at ground level, so shifting the
  // body backwards keeps him on the floor instead of standing in the ground.
  const fall = ease(Math.min(1, a.dead));
  f.pivot.rotation.x = -fall * Math.PI / 2 * 0.94;
  f.body.position.z = fall * 0.22;
  if (fall > 0.02) {
    // limp limbs only while dying: writing these every frame used to pin the
    // arms at rest and the attack swing never showed
    f.arms.right.pivot.rotation.x = -2.4 * fall;
    f.arms.left.pivot.rotation.x = -2.1 * fall;
    f.legs.left.pivot.rotation.x = Math.max(f.legs.left.pivot.rotation.x, 0) - 0.5 * fall;
    f.legs.right.pivot.rotation.x = Math.max(f.legs.right.pivot.rotation.x, 0) - 0.5 * fall;
    f.headPivot.rotation.x = -0.3 * fall;
  }
}

export function triggerSwing(f) {
  f.anim.swing = 1;
}
export function triggerHurt(f) {
  f.anim.hurt = 1;
}

// ------------------------------------------------------------------ fx
const fxItems = [];

export function spawnSwingArc(scene, x, z, angle) {
  const geo = new THREE.RingGeometry(0.5, 1.15, 20, 1, -0.7, 1.4);
  const mat = new THREE.MeshBasicMaterial({
    color: 0xffffff, transparent: true, opacity: 0.5, side: THREE.DoubleSide,
    depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const m = new THREE.Mesh(geo, mat);
  m.rotation.x = -Math.PI / 2;
  m.rotation.z = angle;
  m.position.set(x, 0.9, z);
  scene.add(m);
  fxItems.push({ mesh: m, ttl: 0.22, life: 0.22, kind: 'arc' });
}

export function spawnDust(scene, x, z, color, n = 8, power = 2.4) {
  const mat = new THREE.MeshLambertMaterial({ color });
  const geo = new THREE.BoxGeometry(0.1, 0.1, 0.1);
  for (let i = 0; i < n; i++) {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, 0.15, z);
    m.rotation.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
    scene.add(m);
    const a = Math.random() * Math.PI * 2;
    const sp = power * (0.4 + Math.random() * 0.9);
    fxItems.push({
      mesh: m, ttl: 0.9, life: 0.9, kind: 'dust',
      vel: new THREE.Vector3(Math.cos(a) * sp, 2.2 + Math.random() * 1.8, Math.sin(a) * sp),
      spin: new THREE.Vector3((Math.random() - 0.5) * 8, (Math.random() - 0.5) * 8, (Math.random() - 0.5) * 8),
    });
  }
}

const dmgTexCache = new Map();
function dmgTexture(text, color) {
  const key = `${text}|${color}`;
  if (dmgTexCache.has(key)) return dmgTexCache.get(key);
  const { c, g } = canvasOf(128);
  if (g) {
    g.imageSmoothingEnabled = false;
    g.font = 'bold 46px ui-monospace, monospace';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.lineWidth = 8;
    g.strokeStyle = 'rgba(0,0,0,.85)';
    g.strokeText(text, 64, 64);
    g.fillStyle = color;
    g.fillText(text, 64, 64);
  }
  const t = new THREE.CanvasTexture(c);
  t.magFilter = THREE.NearestFilter;
  t.colorSpace = THREE.SRGBColorSpace;
  dmgTexCache.set(key, t);
  return t;
}

export function spawnDamageText(scene, x, y, z, text, color = '#ffe27a') {
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: dmgTexture(text, color), transparent: true, depthTest: false,
  }));
  sprite.scale.set(1.0, 1.0, 1);
  sprite.position.set(x, y, z);
  scene.add(sprite);
  fxItems.push({ mesh: sprite, ttl: 1.0, life: 1.0, kind: 'text',
                 vel: new THREE.Vector3(0, 1.5, 0) });
}

export function updateArtFx(dt) {
  for (let i = fxItems.length - 1; i >= 0; i--) {
    const fx = fxItems[i];
    fx.ttl -= dt;
    const m = fx.mesh;
    if (fx.kind === 'arc') {
      m.material.opacity = 0.5 * (fx.ttl / fx.life);
      m.scale.setScalar(1 + (1 - fx.ttl / fx.life) * 0.35);
    } else if (fx.kind === 'dust') {
      fx.vel.y -= 9 * dt;
      m.position.addScaledVector(fx.vel, dt);
      m.rotation.x += fx.spin.x * dt;
      m.rotation.y += fx.spin.y * dt;
      if (m.position.y < 0.05) { m.position.y = 0.05; fx.vel.y *= -0.35; fx.vel.x *= 0.7; fx.vel.z *= 0.7; }
    } else if (fx.kind === 'text') {
      m.position.addScaledVector(fx.vel, dt);
      fx.vel.y -= 1.2 * dt;
      m.material.opacity = Math.min(1, fx.ttl / fx.life * 1.6);
    }
    if (fx.ttl <= 0) {
      if (m.parent) m.parent.remove(m);
      if (fx.kind === 'text') m.material.dispose();
      fxItems.splice(i, 1);
    }
  }
  return fxItems.length;
}

// nameplate sprites ("ИИ" / "ПРОФ") drawn crisp
export function makeLabel(text, color) {
  const { c, g } = canvasOf(128);
  if (g) {
    g.font = 'bold 34px ui-monospace, monospace';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.lineWidth = 6;
    g.strokeStyle = 'rgba(0,0,0,.9)';
    g.strokeText(text, 64, 64);
    g.fillStyle = color;
    g.fillText(text, 64, 64);
  }
  const t = new THREE.CanvasTexture(c);
  t.magFilter = THREE.NearestFilter;
  t.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthTest: false }));
  sp.scale.set(1.1, 1.1, 1);
  sp.position.y = 2.25;
  return sp;
}

export const ART_TEX = TEX;
