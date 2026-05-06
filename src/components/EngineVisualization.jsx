import { useEffect, useRef, useCallback } from 'react';
import * as THREE from 'three';
import { COMPONENT_SENSORS } from '../data/simulation';

const COMPONENT_ORDER = ['fan','lpc','hpc','combustor','hpt','lpt','exhaust'];

// Colors based on health
function healthColor(health, isAnomaly) {
  if (isAnomaly) return new THREE.Color(1, 0, 0);
  if (health > 0.75) return new THREE.Color(0.1, 0.9, 0.4);
  if (health > 0.45) return new THREE.Color(0.95, 0.65, 0.1);
  return new THREE.Color(0.95, 0.2, 0.1);
}

export default function EngineVisualization({ componentHealth, sensorImportance, onHover, anomalyComponent }) {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const meshesRef = useRef(new Map());
  const frameRef = useRef(0);
  const mouseRef = useRef({ x: 0, y: 0 });
  const isDragging = useRef(false);
  const lastMouse = useRef({ x: 0, y: 0 });
  const rotationRef = useRef({ x: 0.18, y: 0 });
  const pulseRef = useRef(0);
  const raycaster = useRef(new THREE.Raycaster());
  const hoveredRef = useRef(null);

  const buildScene = useCallback(() => {
    const mount = mountRef.current;
    if (!mount) return;
    const w = mount.clientWidth, h = mount.clientHeight;

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050d1a);
    scene.fog = new THREE.Fog(0x050d1a, 18, 35);
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(50, w / h, 0.1, 100);
    camera.position.set(0, 1.8, 10);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.shadowMap.enabled = true;
    mount.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Lights
    scene.add(new THREE.AmbientLight(0x112233, 0.8));
    const dir = new THREE.DirectionalLight(0xffffff, 1.2);
    dir.position.set(5, 8, 5);
    dir.castShadow = true;
    scene.add(dir);
    const pt = new THREE.PointLight(0x00aaff, 0.6, 20);
    pt.position.set(-3, 3, 3);
    scene.add(pt);

    // Grid floor
    const grid = new THREE.GridHelper(20, 30, 0x112244, 0x0a1530);
    grid.position.y = -2.5;
    scene.add(grid);

    // Engine body — main nacelle
    const nacelleMat = new THREE.MeshStandardMaterial({ color: 0x1a2a3a, metalness: 0.8, roughness: 0.3 });
    const nacelleGeom = new THREE.CylinderGeometry(0.9, 0.85, 8.5, 32, 1, true);
    const nacelle = new THREE.Mesh(nacelleGeom, nacelleMat);
    nacelle.rotation.z = Math.PI / 2;
    nacelle.castShadow = true;
    scene.add(nacelle);

    // Inlet cone
    const inletMat = new THREE.MeshStandardMaterial({ color: 0x223344, metalness: 0.9, roughness: 0.2 });
    const inletGeom = new THREE.ConeGeometry(0.5, 1.4, 20);
    const inlet = new THREE.Mesh(inletGeom, inletMat);
    inlet.rotation.z = -Math.PI / 2;
    inlet.position.set(-5.1, 0, 0);
    scene.add(inlet);

    // Exhaust nozzle
    const nozzleGeom = new THREE.CylinderGeometry(0.55, 0.85, 1.2, 20, 1, true);
    const nozzle = new THREE.Mesh(nozzleGeom, new THREE.MeshStandardMaterial({ color: 0x1a1a1a, metalness: 0.9, roughness: 0.15 }));
    nozzle.rotation.z = Math.PI / 2;
    nozzle.position.set(4.85, 0, 0);
    scene.add(nozzle);

    // Pylon (engine mount)
    const pylonGeom = new THREE.BoxGeometry(0.25, 1.5, 4.5);
    const pylonMesh = new THREE.Mesh(pylonGeom, new THREE.MeshStandardMaterial({ color: 0x111820, metalness: 0.85, roughness: 0.4 }));
    pylonMesh.position.set(0, 1.6, 0);
    scene.add(pylonMesh);

    // Build interactive engine stage discs/rings (7 components)
    const STAGE_X = [-4.2, -2.8, -1.5, 0, 1.4, 2.8, 4.0];
    const STAGE_R = [0.88, 0.76, 0.80, 0.84, 0.78, 0.72, 0.66];
    const STAGE_THICK = [0.55, 0.48, 0.48, 0.52, 0.48, 0.42, 0.38];

    const meshMap = new Map();
    COMPONENT_ORDER.forEach((comp, i) => {
      const r = STAGE_R[i], t = STAGE_THICK[i];
      const geom = new THREE.CylinderGeometry(r, r, t, 28);
      const health = componentHealth[comp] ?? 1;
      const color = healthColor(health, comp === anomalyComponent);
      const mat = new THREE.MeshStandardMaterial({
        color,
        emissive: color,
        emissiveIntensity: 0.25 + (1 - health) * 0.5,
        metalness: 0.7,
        roughness: 0.25,
        transparent: true,
        opacity: 0.88,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.rotation.z = Math.PI / 2;
      mesh.position.set(STAGE_X[i], 0, 0);
      mesh.userData.component = comp;
      mesh.castShadow = true;
      scene.add(mesh);
      meshMap.set(comp, mesh);

      // Blade lines (decorative rings)
      const ringGeom = new THREE.TorusGeometry(r * 0.88, 0.025, 8, 28);
      const ringMat = new THREE.MeshStandardMaterial({ color: 0x334455, metalness: 0.9, roughness: 0.2 });
      [-t * 0.3, t * 0.3].forEach(dx => {
        const ring = new THREE.Mesh(ringGeom, ringMat);
        ring.position.set(STAGE_X[i] + dx, 0, 0);
        ring.rotation.y = Math.PI / 2;
        scene.add(ring);
      });
    });
    meshesRef.current = meshMap;

    // Shaft (center axis)
    const shaftGeom = new THREE.CylinderGeometry(0.12, 0.12, 9, 16);
    const shaft = new THREE.Mesh(shaftGeom, new THREE.MeshStandardMaterial({ color: 0x334455, metalness: 0.95, roughness: 0.1 }));
    shaft.rotation.z = Math.PI / 2;
    scene.add(shaft);

    // Sensor value indicators (small point lights per component for glow effect)
    COMPONENT_ORDER.forEach((comp, i) => {
      const health = componentHealth[comp] ?? 1;
      const col = healthColor(health, comp === anomalyComponent);
      const pt2 = new THREE.PointLight(col, 0.5 + (1 - health) * 1.0, 3);
      pt2.position.set(STAGE_X[i], 0.5, 0.5);
      pt2.userData.glowComp = comp;
      pt2.userData.stageX = STAGE_X[i];
      scene.add(pt2);
    });
  }, []);

  useEffect(() => {
    buildScene();

    const mount = mountRef.current;

    const onMouseDown = (e) => { isDragging.current = true; lastMouse.current = { x: e.clientX, y: e.clientY }; };
    const onMouseUp = () => { isDragging.current = false; };
    const onMouseMove = (e) => {
      const rect = mount?.getBoundingClientRect();
      if (rect) {
        mouseRef.current = {
          x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
          y: -((e.clientY - rect.top) / rect.height) * 2 + 1,
        };
      }
      if (isDragging.current) {
        const dx = e.clientX - lastMouse.current.x;
        const dy = e.clientY - lastMouse.current.y;
        rotationRef.current.y += dx * 0.008;
        rotationRef.current.x = Math.max(-0.5, Math.min(0.6, rotationRef.current.x + dy * 0.005));
        lastMouse.current = { x: e.clientX, y: e.clientY };
      }
    };
    const onWheel = (e) => {
      if (cameraRef.current) {
        cameraRef.current.position.z = Math.max(5, Math.min(18, cameraRef.current.position.z + e.deltaY * 0.01));
      }
    };

    mount?.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mouseup', onMouseUp);
    mount?.addEventListener('mousemove', onMouseMove);
    mount?.addEventListener('wheel', onWheel);

    // Animation loop
    let tick = 0;
    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);
      tick++;
      pulseRef.current = (Math.sin(tick * 0.08) + 1) / 2;

      const scene = sceneRef.current;
      const camera = cameraRef.current;
      const renderer = rendererRef.current;
      if (!scene || !camera || !renderer) return;

      // Rotate scene group by dragging
      scene.rotation.x = rotationRef.current.x;
      scene.rotation.y = rotationRef.current.y;

      // Slow auto-rotation when not dragging
      if (!isDragging.current) {
        rotationRef.current.y += 0.002;
      }

      // Raycaster for hover
      const mouseVec = new THREE.Vector2(mouseRef.current.x, mouseRef.current.y);
      raycaster.current.setFromCamera(mouseVec, camera);
      const interactable = [...meshesRef.current.values()];
      const intersects = raycaster.current.intersectObjects(interactable);
      const hit = intersects[0]?.object?.userData?.component;
      if (hit !== hoveredRef.current) {
        hoveredRef.current = hit ?? null;
        if (hit) {
          const sensors = COMPONENT_SENSORS[hit] ?? [];
          const imp = sensors.reduce((acc, s) => acc + (sensorImportance[s] ?? 0), 0);
          onHover(hit, sensors, imp);
        } else {
          onHover(null, [], 0);
        }
      }

      // Update emissive + glow per component
      meshesRef.current.forEach((mesh, comp) => {
        const health = componentHealth[comp] ?? 1;
        const isAnomaly = comp === anomalyComponent;
        const mat = mesh.material;
        const col = healthColor(health, isAnomaly);
        mat.color.set(col);
        mat.emissive.set(col);
        const pulse = isAnomaly ? pulseRef.current : 0;
        mat.emissiveIntensity = 0.2 + (1 - health) * 0.6 + pulse * 0.4;
        mat.needsUpdate = true;
      });

      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!mount || !cameraRef.current || !rendererRef.current) return;
      const w = mount.clientWidth, h = mount.clientHeight;
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(frameRef.current);
      mount?.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('mouseup', onMouseUp);
      mount?.removeEventListener('mousemove', onMouseMove);
      mount?.removeEventListener('wheel', onWheel);
      window.removeEventListener('resize', handleResize);
      rendererRef.current?.dispose();
      if (mount && rendererRef.current) {
        mount.removeChild(rendererRef.current.domElement);
      }
    };
  }, []);

  // Update component colors when health changes (without rebuilding scene)
  useEffect(() => {
    meshesRef.current.forEach((mesh, comp) => {
      const health = componentHealth[comp] ?? 1;
      const isAnomaly = comp === anomalyComponent;
      const mat = mesh.material;
      const col = healthColor(health, isAnomaly);
      mat.color.set(col);
      mat.emissive.set(col);
      mat.emissiveIntensity = 0.2 + (1 - health) * 0.6;
    });
  }, [componentHealth, anomalyComponent]);

  return (
    <div ref={mountRef} style={{ width: '100%', height: '100%', cursor: 'grab', borderRadius: '8px', overflow: 'hidden' }} />
  );
}
