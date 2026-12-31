import * as THREE from './vendor/three.module.mjs';
import {createPoseControls} from './camera_controls.mjs';

function decode(base64, Type) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Type(bytes.buffer);
}

async function start() {
  const host = document.getElementById('map-viewport');
  if (!host) {
    requestAnimationFrame(start);
    return;
  }
  const response = await fetch('/_pose_map_data');
  if (!response.ok) throw new Error('Pose map data could not be loaded');
  const data = await response.json();
  const positions = decode(data.positions, Float32Array);
  const colors = decode(data.colors, Uint8Array);
  const offsets = [0, data.uncoveredCount];
  const counts = [data.uncoveredCount, data.referenceCount - data.uncoveredCount];
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#ffffff');
  const camera = new THREE.PerspectiveCamera(44, 1, .001, 10000);
  camera.up.set(0, 0, 1);
  const target = new THREE.Vector3(...data.center);
  const eyeOffset = new THREE.Vector3(.18, -1.05, .52).normalize()
    .multiplyScalar(data.span * 1.3);
  const initialEye = target.clone().add(eyeOffset);
  camera.position.copy(initialEye);
  const renderer = new THREE.WebGLRenderer({
    antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: true
  });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  host.appendChild(renderer.domElement);
  const {controls, applyPan, resetPan} =
    createPoseControls(camera, renderer.domElement, host, target, render);

  const clouds = counts.map((count, layer) => {
    const start = offsets[layer] * 3;
    const end = start + count * 3;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position',
      new THREE.Float32BufferAttribute(positions.subarray(start, end), 3));
    geometry.setAttribute('color',
      new THREE.Uint8BufferAttribute(colors.subarray(start, end), 3, true));
    const material = new THREE.PointsMaterial({
      size: 3.2, sizeAttenuation: false,
      vertexColors: true, transparent: true, opacity: [1, .85][layer],
      depthWrite: false
    });
    const cloud = new THREE.Points(geometry, material);
    scene.add(cloud);
    return cloud;
  });
  const layerIds = ['layer-uncovered', 'layer-covered'];
  layerIds.forEach((id, index) => {
    const button = document.getElementById(id);
    button.addEventListener('click', () => {
      clouds[index].visible = !clouds[index].visible;
      button.setAttribute('aria-pressed', String(clouds[index].visible));
      render();
    });
  });
  const marker = document.getElementById('map-selected');
  const tooltip = document.getElementById('map-hover');
  const ticks = document.getElementById('map-scale-ticks');
  for (let i = 5; i >= 0; i--) {
    const value = data.scoreMin + (data.scoreMax - data.scoreMin) * i / 5;
    const item = document.createElement('span');
    item.textContent = Number(value.toFixed(2)).toString();
    ticks.appendChild(item);
  }
  let selected = 0;
  let visible = null;
  const point = new THREE.Vector3();
  function render() {
    renderer.render(scene, camera);
    if (selected == null || selected >= data.referenceCount ||
        (visible && !visible.has(selected)) ||
        !clouds[selected < data.uncoveredCount ? 0 : 1].visible) {
      marker.style.display = 'none';
      return;
    }
    point.fromArray(positions, selected * 3).project(camera);
    if (point.z < -1 || point.z > 1 || Math.abs(point.x) > 1 || Math.abs(point.y) > 1) {
      marker.style.display = 'none';
      return;
    }
    const width = host.clientWidth, height = host.clientHeight;
    marker.style.left = ((point.x + 1) * width / 2) + 'px';
    marker.style.top = ((1 - point.y) * height / 2) + 'px';
    marker.style.display = 'block';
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
  new ResizeObserver(resize).observe(host);
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  function hit(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(2 * (event.clientX - rect.left) / rect.width - 1,
                1 - 2 * (event.clientY - rect.top) / rect.height);
    raycaster.setFromCamera(pointer, camera);
    raycaster.params.Points.threshold =
      5 * 2 * camera.position.distanceTo(controls.target) *
      Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / rect.height;
    const matches = raycaster.intersectObjects(clouds.filter(c => c.visible));
    if (!matches.length) return null;
    const match = matches[0];
    const layer = clouds.indexOf(match.object);
    return offsets[layer] + match.index;
  }
  let down = null;
  renderer.domElement.addEventListener('pointerdown', event => {
    down = {x: event.clientX, y: event.clientY, button: event.button};
    tooltip.style.display = 'none';
  });
  renderer.domElement.addEventListener('pointerup', event => {
    if (!down || down.button !== 0 ||
        Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) {
      down = null;
      return;
    }
    down = null;
    const id = hit(event);
    if (id !== null) window.dash_clientside.set_props('selected', {data: id});
  });
  let hoverFrame = 0;
  renderer.domElement.addEventListener('pointermove', event => {
    if (event.buttons) {
      tooltip.style.display = 'none';
      return;
    }
    if (hoverFrame) cancelAnimationFrame(hoverFrame);
    hoverFrame = requestAnimationFrame(() => {
      hoverFrame = 0;
      const id = hit(event);
      if (id === null) {
        tooltip.style.display = 'none';
        return;
      }
      const rgb = colors.subarray(id * 3, id * 3 + 3);
      const linear = Array.from(rgb, v => {
        const x = v / 255;
        return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
      });
      const luminance = .2126 * linear[0] + .7152 * linear[1] + .0722 * linear[2];
      tooltip.textContent = data.labels[id];
      tooltip.style.backgroundColor = 'rgb(' + Array.from(rgb).join(',') + ')';
      tooltip.style.color = 1.05 / (luminance + .05) < 3 ? '#1f2933' : '#ffffff';
      const rect = host.getBoundingClientRect();
      tooltip.style.left = Math.min(event.clientX - rect.left + 12, rect.width - 240) + 'px';
      tooltip.style.top = Math.max(0, event.clientY - rect.top - 24) + 'px';
      tooltip.style.display = 'block';
    });
  });
  renderer.domElement.addEventListener('pointerleave', () => tooltip.style.display = 'none');
  document.getElementById('map-download').addEventListener('click', () => {
    render();
    renderer.domElement.toBlob(blob => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'pose_coverage_map.png';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  });
  function setFilter(ids) {
    visible = ids === null ? null : new Set(ids);
    const filtered = [[], []];
    if (ids !== null) {
      ids.forEach(id => filtered[id < data.uncoveredCount ? 0 : 1]
        .push(id - offsets[id < data.uncoveredCount ? 0 : 1]));
    }
    for (let layer = 0; layer < 2; layer++) {
      clouds[layer].geometry.setIndex(ids === null ? null :
        new THREE.Uint32BufferAttribute(filtered[layer], 1));
    }
    render();
  }
  function setSelected(id) {
    selected = id;
    render();
  }
  function reset() {
    resetPan();
    camera.position.copy(initialEye);
    controls.target.copy(target);
    controls.update();
    render();
  }
  window.PoseMap = {setFilter, setSelected, reset};
  setFilter(window.poseMapPendingFilter ?? null);
  setSelected(window.poseMapPendingSelected ?? 0);
  resize();
}
start().catch(error => {
  const host = document.getElementById('map-viewport');
  if (host) host.textContent = 'Map failed to load: ' + error.message;
  console.error(error);
});
