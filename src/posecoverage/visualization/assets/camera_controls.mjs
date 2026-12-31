import * as THREE from './vendor/three.module.mjs';
import {OrbitControls} from './vendor/OrbitControls.mjs';

export function createPoseControls(camera, canvas, host, target, render) {
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(target);
  controls.enableDamping = false;
  controls.enablePan = false;
  controls.rotateSpeed = .7;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE, MIDDLE: -1, RIGHT: -1
  };
  controls.update();
  controls.addEventListener('change', render);

  let panX = 0, panY = 0, pointer = null;
  const zoomOffset = new THREE.Vector3();
  function applyPan() {
    const width = Math.max(host.clientWidth, 1);
    const height = Math.max(host.clientHeight, 1);
    camera.setViewOffset(width, height, -panX, -panY, width, height);
  }
  function resetPan() {
    panX = panY = 0;
    camera.clearViewOffset();
  }
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 1 && event.button !== 2) return;
    pointer = {id: event.pointerId, button: event.button,
               x: event.clientX, y: event.clientY};
    canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  canvas.addEventListener('pointermove', event => {
    if (!pointer || event.pointerId !== pointer.id) return;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    if (pointer.button === 2) {
      panX += dx;
      panY += dy;
      applyPan();
      render();
    } else {
      zoomOffset.subVectors(camera.position, controls.target);
      const distance = zoomOffset.length();
      const next = THREE.MathUtils.clamp(distance * Math.exp(dy * .008),
                                         controls.minDistance, controls.maxDistance);
      camera.position.copy(controls.target).addScaledVector(zoomOffset, next / distance);
      controls.update();
    }
  });
  for (const type of ['pointerup', 'pointercancel']) {
    canvas.addEventListener(type, event => {
      if (pointer?.id === event.pointerId) pointer = null;
    });
  }
  return {controls, applyPan, resetPan};
}
