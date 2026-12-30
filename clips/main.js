// An animated character as a Kinect v2 would see it, for test clips with the
// right answer in them: make_clip.py, beside this, makes a clip of its pictures.
//
// Whatever runs it gives it `scene`, `camera` (a PerspectiveCamera) and
// `param(name, default, min, max)`, calls update(time, dt) before each
// picture, and keeps the pictures as PNGs and what is logged as a text file.
//
// The picture: red and green are the depth in millimetres (red × 256 +
// green, 0 for none), blue the infrared brightness (the sensor's own light:
// brighter facing it and nearer, and by how light the character's own
// colours and textures are). The camera is the sensor, 1 m up, level.
// Every frame logs "KJ <time> <25 joints × xyz>": the Kinect's joints from
// the rig's bones, in its camera space (metres, x to the sensor's left, y
// up, z away).
//
// Render at 512 × 424, no antialiasing, 30 pictures a second; no colour
// conversion of the output. Models: Xbot, Michelle and Soldier from three.js's
// examples, in models/. The clips: standing (Model 0, Clip 2), walking (0, 6),
// running (0, 3), turning (0, 2, Turn 36), side-on (0, 6, Facing 90), far (0,
// 6, Distance 4), near (0, 0, Distance 1.4), samba (1, 0), soldier (2, 3).

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const MODELS = ['Xbot', 'Michelle', 'Soldier'];
const SENSOR_HEIGHT = 1.0;
const FOV_Y = 60; // the depth camera's, top to bottom

scene.background = new THREE.Color(0, 0, 0);
camera.fov = FOV_Y;
camera.near = 0.3;
camera.far = 12;
camera.position.set(0, SENSOR_HEIGHT, 0);
camera.rotation.set(0, 0, 0);
camera.updateProjectionMatrix();

const material = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  uniforms: { albedo: { value: 0.6 }, map: { value: null }, mapped: { value: 0 } },
  vertexShader: /* glsl */ `
    #include <common>
    #include <skinning_pars_vertex>
    varying vec3 vView;
    varying vec3 vNormal;
    varying vec2 vMapUv;
    void main() {
      vMapUv = uv;
      #include <beginnormal_vertex>
      #include <skinbase_vertex>
      #include <skinnormal_vertex>
      #include <defaultnormal_vertex>
      #include <begin_vertex>
      #include <skinning_vertex>
      #include <project_vertex>
      vView = mvPosition.xyz;
      vNormal = transformedNormal;
    }`,
  fragmentShader: /* glsl */ `
    uniform float albedo;
    uniform sampler2D map;
    uniform float mapped;
    varying vec3 vView;
    varying vec3 vNormal;
    varying vec2 vMapUv;
    void main() {
      float mm = floor(-vView.z * 1000.0 + 0.5);
      float facing = abs(dot(normalize(vNormal), normalize(vView)));
      float d = length(vView);
      float light = albedo;
      if (mapped > 0.5) light *= 0.3 + 0.9 * dot(texture2D(map, vMapUv).rgb, vec3(0.299, 0.587, 0.114));
      float ir = sqrt(clamp(light * 4.0 * facing / (d * d), 0.0, 1.0));
      gl_FragColor = vec4(floor(mm / 256.0) / 255.0, mod(mm, 256.0) / 255.0, ir, 1.0);
    }`,
});
const room = material.clone();
room.uniforms.albedo.value = 0.35;

// A room: floor, back wall.
const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), room);
floor.rotation.x = -Math.PI / 2;
floor.position.z = -6;
scene.add(floor);
const wall = new THREE.Mesh(new THREE.PlaneGeometry(12, 6), room);
wall.position.set(0, 3, -5);
scene.add(wall);

let loading = false, root = null, mixer = null, bones = null;
const find = (name) => root.getObjectByName('mixamorig' + name) ?? root.getObjectByName('mixamorig:' + name);

function load(model, clip) {
  loading = true;
  new GLTFLoader().loadAsync(new URL(`./models/${MODELS[model]}.glb`, import.meta.url).href).then((gltf) => {
    root = gltf.scene;
    root.traverse((o) => {
      if (o.isMesh) {
        // As light in infrared as its colours are to the eye: near enough.
        const own = o.material, m = material.clone();
        if (own.map) {
          m.uniforms.map.value = own.map;
          m.uniforms.mapped.value = 1;
        } else if (own.color) {
          m.uniforms.albedo.value = 0.25 + 0.5 * (0.299 * own.color.r + 0.587 * own.color.g + 0.114 * own.color.b);
        }
        o.material = m;
        o.frustumCulled = false;
      }
    });
    scene.add(root);
    mixer = new THREE.AnimationMixer(root);
    const clips = gltf.animations;
    console.log('KC ' + clips.map((c) => c.name).join(' '));
    if (clips.length) mixer.clipAction(clips[Math.min(clip, clips.length - 1)]).play();
    const b = (name) => find(name);
    const or = (...names) => names.map(b).find(Boolean);
    // The Kinect's 25 joints, each from one bone or halfway between two.
    bones = [
      [b('Hips')], [b('Spine1')], [b('Neck'), b('Head')], [b('Head'), or('HeadTop_End', 'Head')],
      [b('LeftArm')], [b('LeftForeArm')], [b('LeftHand')], [b('LeftHand'), or('LeftHandMiddle1', 'LeftHand')],
      [b('RightArm')], [b('RightForeArm')], [b('RightHand')], [b('RightHand'), or('RightHandMiddle1', 'RightHand')],
      [b('LeftUpLeg')], [b('LeftLeg')], [b('LeftFoot')], [or('LeftToeBase', 'LeftFoot')],
      [b('RightUpLeg')], [b('RightLeg')], [b('RightFoot')], [or('RightToeBase', 'RightFoot')],
      [b('Neck')],
      [or('LeftHandMiddle4', 'LeftHandMiddle3', 'LeftHandMiddle1', 'LeftHand')], [or('LeftHandThumb4', 'LeftHandThumb3', 'LeftHandThumb2', 'LeftHand')],
      [or('RightHandMiddle4', 'RightHandMiddle3', 'RightHandMiddle1', 'RightHand')], [or('RightHandThumb4', 'RightHandThumb3', 'RightHandThumb2', 'RightHand')],
    ];
  });
}

const _a = new THREE.Vector3(), _b = new THREE.Vector3();
let turned = 0;

export function update(time, dt) {
  const model = Math.round(param('Model', 0, 0, MODELS.length - 1));
  const clip = Math.round(param('Clip', 0, 0, 12));
  const distance = param('Distance', 2.5, 0.8, 4.5);
  const side = param('Side', 0, -2, 2);
  const facing = param('Facing', 0, -180, 180);
  const turn = param('Turn', 0, -180, 180);
  if (!loading) load(model, clip);
  if (!root) return;
  mixer.update(dt);
  turned += turn * dt;
  // The models face +z, which is at the sensor.
  root.position.set(-side, 0, -distance);
  root.rotation.y = THREE.MathUtils.degToRad(facing + turned);
  root.updateMatrixWorld(true);
  let line = 'KJ ' + time.toFixed(4);
  for (const pair of bones) {
    pair[0].getWorldPosition(_a);
    if (pair[1]) _a.lerp(pair[1].getWorldPosition(_b), 0.5);
    line += ` ${(-_a.x).toFixed(4)} ${(_a.y - SENSOR_HEIGHT).toFixed(4)} ${(-_a.z).toFixed(4)}`;
  }
  console.log(line);
}
