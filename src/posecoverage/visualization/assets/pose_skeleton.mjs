import * as THREE from './vendor/three.module.mjs';
import {createPoseControls} from './camera_controls.mjs';

function start() {
  const host = document.getElementById('pose-preview');
  if (!host) {
    requestAnimationFrame(start);
    return;
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#ffffff');
  const camera = new THREE.PerspectiveCamera(40, 1, .01, 100);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  host.appendChild(renderer.domElement);
  const grid = new THREE.BufferGeometry();
  const vertices = [];
  for (let value = -.45; value <= .451; value += .225) {
    vertices.push(-.45, value, 0, .45, value, 0,
                  value, -.45, 0, value, .45, 0);
  }
  grid.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
  scene.add(new THREE.LineSegments(grid, new THREE.LineBasicMaterial({color: '#e1e5e8'})));
  for (const [end, color] of [
    [[.15, 0, 0], '#d64c4c'],
    [[0, .15, 0], '#278458'],
    [[0, 0, .15], '#3b71c7']
  ]) {
    const axis = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(), new THREE.Vector3(...end)
    ]);
    scene.add(new THREE.Line(axis, new THREE.LineBasicMaterial({color})));
  }

  const jointGeometry = new THREE.SphereGeometry(.013, 8, 6);
  const boneGeometry = new THREE.CylinderGeometry(.008, .008, 1, 6);
  const up = new THREE.Vector3(0, 1, 0);
  const from = new THREE.Vector3(), to = new THREE.Vector3(), direction = new THREE.Vector3();
  const groups = [
    makeSkeleton('#176b9a', '#3199c4'),
    makeSkeleton('#bb531f', '#ec7838')
  ];
  groups.forEach(item => item.group.visible = false);
  function makeSkeleton(boneColor, jointColor) {
    const group = new THREE.Group();
    const boneMaterial = new THREE.MeshBasicMaterial({color: boneColor});
    const jointMaterial = new THREE.MeshBasicMaterial({color: jointColor});
    const bones = Array.from({length: 22}, () =>
      new THREE.Mesh(boneGeometry, boneMaterial));
    const joints = Array.from({length: 22}, () =>
      new THREE.Mesh(jointGeometry, jointMaterial));
    bones.forEach(mesh => group.add(mesh));
    joints.forEach(mesh => group.add(mesh));
    scene.add(group);
    return {group, bones, joints};
  }

  let target = new THREE.Vector3(0, 0, .75);
  let initialEye = new THREE.Vector3(.8, -3, 1.8);
  const {controls, applyPan, resetPan} =
    createPoseControls(camera, renderer.domElement, host, target, render);
  function render() {
    renderer.render(scene, camera);
  }
  function resize() {
    const width = Math.max(host.clientWidth, 1);
    const height = Math.max(host.clientHeight, 1);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    applyPan();
    renderer.setSize(width, height, false);
    render();
  }
  function reset() {
    resetPan();
    camera.position.copy(initialEye);
    controls.target.copy(target);
    controls.update();
    render();
  }
  function fit(bounds) {
    const [xy, zLow, zHigh] = bounds;
    target.set(0, 0, (zLow + zHigh) / 2);
    const radius = Math.max(3.0 * xy, 1.6 * (zHigh - zLow));
    initialEye = target.clone().add(
      new THREE.Vector3(.48, -1.55, .56).normalize().multiplyScalar(radius)
    );
    reset();
  }
  function updateSkeleton(skeleton, pose, parents) {
    pose.forEach((point, i) => {
      skeleton.joints[i].position.set(...point);
      const parent = parents[i];
      const bone = skeleton.bones[i];
      if (parent < 0) {
        bone.visible = false;
        return;
      }
      bone.visible = true;
      from.set(...pose[parent]);
      to.set(...point);
      direction.subVectors(to, from);
      const length = direction.length();
      bone.position.copy(from).add(to).multiplyScalar(.5);
      bone.quaternion.setFromUnitVectors(up, direction.normalize());
      bone.scale.set(1, length, 1);
    });
  }

  let currentId = null, pendingId = null, showNearest = false, token = 0;
  async function setPose(id, show) {
    showNearest = show;
    if (id == null) {
      ++token;
      pendingId = currentId = null;
      groups.forEach(item => item.group.visible = false);
      render();
      return;
    }
    if (id === currentId) {
      groups[1].group.visible = showNearest;
      render();
      return;
    }
    if (id === pendingId) return;
    pendingId = id;
    const requestToken = ++token;
    try {
      const response = await fetch('/_pose_skeleton_data?id=' + encodeURIComponent(id));
      if (!response.ok) throw new Error('Skeleton data could not be loaded');
      const payload = await response.json();
      if (requestToken !== token) return;
      currentId = id;
      updateSkeleton(groups[0], payload.reference, payload.parents);
      updateSkeleton(groups[1], payload.nearest, payload.parents);
      groups[0].group.visible = true;
      groups[1].group.visible = showNearest;
      fit(payload.bounds);
    } finally {
      if (requestToken === token) pendingId = null;
    }
  }

  new ResizeObserver(resize).observe(host);
  window.PoseSkeleton = {setPose, reset};
  const pending = window.poseSkeletonPending;
  if (pending) setPose(pending.id, pending.show).catch(console.error);
  resize();
}
start();
