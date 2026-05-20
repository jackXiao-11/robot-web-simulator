/* ============================================================================
   Robot Arm Simulation – Application Logic
   Extracted from index.html with ALL WebSocket message formats and
   sending logic preserved exactly.  No IK/motion logic is modified.
   ============================================================================ */

const App = (() => {

  // ==========================================================================
  //  Configuration
  // ==========================================================================
  const RECONNECT_DELAY_MS = 3000;
  const DEG = 180.0 / Math.PI;

  // ==========================================================================
  //  State
  // ==========================================================================
  let controlMode = 'joint';          // 'joint' | 'task'
  let currentJointAnglesRad = [];     // latest joint angles from WebSocket
  let jointInfoList = [];             // joint metadata from /api/joints
  let wsState = null, wsImage = null;
  let wsStateActive = false, wsImageActive = false;
  let stateReconnectTimer = null, imageReconnectTimer = null;
  let lastStateTime = 0, frameCount = 0;

  // ==========================================================================
  //  Helpers
  // ==========================================================================
  const radToDeg = (r) => (r ?? 0) * DEG;
  const degToRad = (d) => (d ?? 0) / DEG;
  const $ = (id) => document.getElementById(id);

  // --------------------------------------------------------------------------
  //  REST API helpers (simple fetch wrappers)
  // --------------------------------------------------------------------------
  async function apiGet(path) {
    try {
      const r = await fetch(path);
      if (!r.ok) throw { status: r.status, detail: await r.text() };
      return await r.json();
    } catch (e) {
      console.error('apiGet', path, e);
      return null;
    }
  }

  async function apiPost(path, body) {
    try {
      const r = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        const text = await r.text();
        return { status: 'error', detail: text || `HTTP ${r.status}` };
      }
      return await r.json();
    } catch (e) {
      console.error('apiPost', path, e);
      return { status: 'error', detail: String(e) };
    }
  }

  // ==========================================================================
  //  UI – Joint Slider Rows
  // ==========================================================================
  function createJointSliders(infoList) {
    jointInfoList = infoList;
    const container = $('joint-sliders');
    if (!container) return;

    container.innerHTML = '';

    infoList.forEach((joint, i) => {
      const lowerDeg = radToDeg(joint.lower_limit);
      const upperDeg = radToDeg(joint.upper_limit);
      const restDeg  = radToDeg(joint.rest_angle);

      const row = document.createElement('div');
      row.className = 'slider-row';

      const label = document.createElement('span');
      label.className = 'slider-label';
      label.textContent = joint.name || `Joint ${i + 1}`;

      const slider = document.createElement('input');
      slider.type = 'range';
      slider.min = lowerDeg.toFixed(2);
      slider.max = upperDeg.toFixed(2);
      slider.step = '0.01';
      slider.value = restDeg.toFixed(3);
      slider.dataset.index = i;

      const valSpan = document.createElement('span');
      valSpan.className = 'slider-value';
      valSpan.id = 'jval-' + i;
      valSpan.textContent = restDeg.toFixed(2) + '°';

      // ---- Event: slider input (immediate send) ----
      slider.addEventListener('input', () => onJointSliderInput(i, slider, valSpan));

      row.appendChild(label);
      row.appendChild(slider);
      row.appendChild(valSpan);
      container.appendChild(row);
    });
  }

  function onJointSliderInput(i, slider, valSpan) {
    const deg = parseFloat(slider.value);
    valSpan.textContent = deg.toFixed(2) + '°';
    sendJointAngles();
  }

  async function sendJointAngles() {
    const sliders = document.querySelectorAll('#joint-sliders input[type=range]');
    const anglesDeg = Array.from(sliders).map(s => parseFloat(s.value));
    const anglesRad = anglesDeg.map(degToRad);

    const n = jointInfoList.length;
    if (anglesRad.length !== n || n === 0) return;

    // ---- Send via WebSocket (MESSAGE FORMAT PRESERVED) ----
    if (wsState && wsState.readyState === WebSocket.OPEN) {
      wsState.send(JSON.stringify({
        type: 'joint_control',
        angles: anglesRad,
      }));
    }

    // ---- Also POST to REST API for durability ----
    await apiPost('/api/joint_control', { joint_angles: anglesRad });
  }

  // ==========================================================================
  //  UI – Task Space IK
  // ==========================================================================
  function switchControlMode(mode) {
    controlMode = mode;

    const btnJoint = $('btn-mode-joint');
    const btnTask  = $('btn-mode-task');
    const jointPanel = $('joint-sliders');
    const taskPanel  = $('task-inputs');

    if (mode === 'joint') {
      btnJoint.classList.add('active');
      btnTask.classList.remove('active');
      if (jointPanel) jointPanel.style.display = '';
      if (taskPanel)  taskPanel.style.display = 'none';
    } else {
      btnJoint.classList.remove('active');
      btnTask.classList.add('active');
      if (jointPanel) jointPanel.style.display = 'none';
      if (taskPanel)  taskPanel.style.display = '';

      // Pre-fill task fields from current EE pose if available
      const ex = $('tx'), ey = $('ty'), ez = $('tz');
      const rx = $('tr'), ry = $('tp'), rz = $('tyw');
      if (ex) ex.value = ($('ee-x')?.textContent || '0.5');
      if (ey) ey.value = ($('ee-y')?.textContent || '0.0');
      if (ez) ez.value = ($('ee-z')?.textContent || '0.6');
      if (rx) rx.value = ($('ee-r')?.textContent  || '0');
      if (ry) ry.value = ($('ee-p')?.textContent  || '0');
      if (rz) rz.value = ($('ee-yaw')?.textContent || '0');
    }
  }

  async function sendTaskIK() {
    const x  = parseFloat($('tx')?.value  || '0');
    const y  = parseFloat($('ty')?.value  || '0');
    const z  = parseFloat($('tz')?.value  || '0');
    const r  = parseFloat($('tr')?.value  || '0');
    const p  = parseFloat($('tp')?.value  || '0');
    const yw = parseFloat($('tyw')?.value || '0');

    const rpyRad = [degToRad(r), degToRad(p), degToRad(yw)];

    // ---- Send via WebSocket (MESSAGE FORMAT PRESERVED) ----
    if (wsState && wsState.readyState === WebSocket.OPEN) {
      wsState.send(JSON.stringify({
        type: 'task_control',
        position: [x, y, z],
        orientation: rpyRad,
      }));
    }

    // ---- Also POST to REST API ----
    const result = await apiPost('/api/task_control', {
      position: [x, y, z],
      orientation: rpyRad,
    });

    const resultDiv = $('ik-result');
    if (!result || result.status === 'error') {
      if (resultDiv) resultDiv.textContent =
        '⚠ 请求失败: ' + (result?.detail || '未知错误');
      return;
    }

    if (result.status === 'success') {
      if (resultDiv) resultDiv.textContent = '逆运动学求解成功 ✓';
      getEEPose();
    } else {
      if (resultDiv) resultDiv.textContent =
        '⚠ 逆运动学求解失败 – ' + (result.message || result.detail || '给定目标位姿无可行解');
    }
  }

  // ==========================================================================
  //  UI – End-Effector Pose
  // ==========================================================================
  async function getEEPose() {
    const result = await apiGet('/api/end_effector_pose');
    if (!result || !Array.isArray(result.position) || result.position.length < 3) return;
    $('ee-x').textContent   = (result.position[0] ?? 0).toFixed(4);
    $('ee-y').textContent   = (result.position[1] ?? 0).toFixed(4);
    $('ee-z').textContent   = (result.position[2] ?? 0).toFixed(4);
    if (Array.isArray(result.orientation) && result.orientation.length >= 3) {
      $('ee-r').textContent   = radToDeg(result.orientation[0] ?? 0).toFixed(2);
      $('ee-p').textContent   = radToDeg(result.orientation[1] ?? 0).toFixed(2);
      $('ee-yaw').textContent = radToDeg(result.orientation[2] ?? 0).toFixed(2);
    }
  }

  // ==========================================================================
  //  Home / Init
  // ==========================================================================
  async function homeRobot() {
    const result = await apiPost('/api/init', {});
    if (result && result.status === 'success') {
      console.log('已回零至:', result.positions);
      if (result.positions) {
        updateJointSlidersFromRadians(result.positions);
        if (window.__updateRobotModel) window.__updateRobotModel(result.positions);
      }
      getEEPose();
      alert('机器人已回零 (所有关节置为 0°)');
    } else {
      alert('回零失败，请检查后端服务。');
    }
  }

  async function initSimulation() {
    const btn = $('btn-init');
    btn.disabled = true;
    btn.textContent = '初始化中...';

    const result = await apiPost('/api/init', {});

    btn.disabled = false;
    btn.textContent = '🔄 初始化仿真';

    if (result && result.status === 'success') {
      console.log('仿真已初始化:', result.message);
      if (result.positions) {
        updateJointSlidersFromRadians(result.positions);
        if (window.__updateRobotModel) window.__updateRobotModel(result.positions);
      }
      getEEPose();
      alert('仿真初始化成功');
    } else {
      alert('初始化仿真失败。');
    }
  }

  function updateJointSlidersFromRadians(radians) {
    if (!radians || !radians.length) return;
    const sliders = document.querySelectorAll('#joint-sliders input[type=range]');
    sliders.forEach((slider, i) => {
      if (i < radians.length) {
        const deg = radToDeg(radians[i]);
        slider.value = deg.toFixed(3);
        const idx = slider.dataset.index;
        const valSpan = $('jval-' + idx);
        if (valSpan) valSpan.textContent = deg.toFixed(2) + '°';
      }
    });
  }

  // ==========================================================================
  //  Load joint info from REST API → populate sliders
  // ==========================================================================
  async function loadJointInfo() {
    const data = await apiGet('/api/joints');
    if (data && Array.isArray(data.joints) && data.joints.length) {
      createJointSliders(data.joints);
    }
  }

  // ==========================================================================
  //  UI – State update from WebSocket
  // ==========================================================================
  function updateStateUI(msg) {
    $('sim-step').textContent = msg.step || 0;

    // FPS estimate
    const now = performance.now();
    if (lastStateTime > 0) {
      frameCount++;
      const elapsed = now - lastStateTime;
      if (elapsed > 1000) {
        $('sim-fps').textContent = Math.round(frameCount / (elapsed / 1000));
        frameCount = 0;
        lastStateTime = now;
      }
    } else {
      lastStateTime = now;
    }

    // EE pose
    if (Array.isArray(msg.ee_position) && msg.ee_position.length >= 3) {
      $('ee-x').textContent   = (msg.ee_position[0] ?? 0).toFixed(4);
      $('ee-y').textContent   = (msg.ee_position[1] ?? 0).toFixed(4);
      $('ee-z').textContent   = (msg.ee_position[2] ?? 0).toFixed(4);
    }
    if (Array.isArray(msg.ee_rpy) && msg.ee_rpy.length >= 3) {
      $('ee-r').textContent   = radToDeg(msg.ee_rpy[0] ?? 0).toFixed(2);
      $('ee-p').textContent   = radToDeg(msg.ee_rpy[1] ?? 0).toFixed(2);
      $('ee-yaw').textContent = radToDeg(msg.ee_rpy[2] ?? 0).toFixed(2);
    }

    // Joint positions (NOT updating sliders to avoid overwriting user input)
    if (Array.isArray(msg.joint_positions) && msg.joint_positions.length) {
      currentJointAnglesRad = msg.joint_positions;

      const degs = msg.joint_positions.map(r => radToDeg(r).toFixed(1)).join(', ');
      const liveDiv = $('joint-live-display');
      if (liveDiv) {
        liveDiv.innerHTML =
          '<span class="ee-label">关节角度 (&deg;):</span> ' +
          '<span style="color:var(--text);">' + degs + '</span>';
      }

      if (window.__updateRobotModel) {
        window.__updateRobotModel(msg.joint_positions);
      }
    }
  }

  // ==========================================================================
  //  WebSocket: State (receive + send)
  // ==========================================================================
  function setStateStatus(status) {
    const dot = $('dot-state');
    const txt = $('txt-state');
    dot.className = 'status-dot ' + (status === 'online' ? 'dot-online' : 'dot-offline');
    txt.textContent = '仿真：' + (status === 'online' ? '运行中' : '离线');
  }

  function connectStateWS() {
    if (stateReconnectTimer) { clearTimeout(stateReconnectTimer); stateReconnectTimer = null; }

    const wsUrl = (window.location.protocol === 'https:' ? 'wss://' : 'ws://')
                  + window.location.host + '/ws/state';
    const ws = new WebSocket(wsUrl);
    wsState = ws;

    ws.onopen = () => {
      setStateStatus('online');
      wsStateActive = true;
      console.log('状态 WebSocket 已连接');
      loadJointInfo();
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        updateStateUI(msg);
      } catch (e) {
        console.error('状态 WebSocket 解析错误:', e);
      }
    };

    ws.onclose = () => {
      wsStateActive = false;
      wsState = null;
      setStateStatus('offline');
      console.log('状态 WebSocket 已断开，', RECONNECT_DELAY_MS, '毫秒后重连');
      stateReconnectTimer = setTimeout(connectStateWS, RECONNECT_DELAY_MS);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  // ==========================================================================
  //  WebSocket: Image
  // ==========================================================================
  function setImageStatus(status) {
    const dot = $('dot-image');
    const txt = $('txt-image');
    dot.className = 'status-dot ' + (status === 'online' ? 'dot-online' : 'dot-offline');
    txt.textContent = '相机: ' + (status === 'online' ? '在线' : '离线');
  }

  function connectImageWS() {
    if (imageReconnectTimer) { clearTimeout(imageReconnectTimer); imageReconnectTimer = null; }

    const wsUrl = (window.location.protocol === 'https:' ? 'wss://' : 'ws://')
                  + window.location.host + '/ws/image';
    const ws = new WebSocket(wsUrl);
    wsImage = ws;

    ws.onopen = () => {
      setImageStatus('online');
      wsImageActive = true;
      console.log('图像 WebSocket 已连接');
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type !== 'image') return;

        // --- RGB ---
        if (msg.rgb) {
          let img = document.getElementById('img-rgb');
          if (!img) {
            img = document.createElement('img');
            img.id = 'img-rgb';
            img.alt = 'RGB 末端摄像头';
            img.style.display = 'block';
            const box = document.querySelector('.camera-box');
            (box || document.body).appendChild(img);
          }
          img.src = msg.rgb;
          img.style.display = 'block';
          const ph = document.getElementById('rgb-ph');
          if (ph) ph.style.display = 'none';
        }

        // --- Depth ---
        if (msg.depth) {
          let img = document.getElementById('img-depth');
          if (!img) {
            img = document.createElement('img');
            img.id = 'img-depth';
            img.alt = '深度图 末端摄像头';
            img.style.display = 'block';
            const boxes = document.querySelectorAll('.camera-box');
            const box = boxes.length >= 2 ? boxes[1] : (boxes[0] || document.body);
            box.appendChild(img);
          }
          img.src = msg.depth;
          img.style.display = 'block';
          const ph = document.getElementById('depth-ph');
          if (ph) ph.style.display = 'none';
        }
      } catch (e) {
        console.error('图像 WebSocket 解析错误:', e);
      }
    };

    ws.onclose = () => {
      wsImageActive = false;
      wsImage = null;
      setImageStatus('offline');
      console.log('图像 WebSocket 已断开，', RECONNECT_DELAY_MS, '毫秒后重连');
      imageReconnectTimer = setTimeout(connectImageWS, RECONNECT_DELAY_MS);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  // ==========================================================================
  //  3D Visualization (Three.js) – deferred to external module if present
  // ==========================================================================
  async function ensureThreeJS() {
    if (typeof THREE !== 'undefined') return true;
    // THREE is loaded via CDN in HTML – if missing, skip 3D
    return false;
  }

  async function loadURDF() {
    const hasThree = await ensureThreeJS();
    if (!hasThree) return;

    // 3D module loaded externally; exposes __loadRobotModel(robotUrl, links)
    if (window.__loadRobotModel) {
      const urdfUrl = './autolife_desktop/urdfs/robot_v0_1.urdf';
      const links = jointInfoList.map(j => ({
        name: j.name,
        lower: j.lower_limit,
        upper: j.upper_limit,
        rest:  j.rest_angle,
      }));
      window.__loadRobotModel(urdfUrl, links);
    }
  }

  // ==========================================================================
  //  Expose public API
  // ==========================================================================
  window.__updateRobotModel = null;  // set by 3D module

  return {
    init() {
      switchControlMode('joint');
      connectStateWS();
      connectImageWS();

      // Bind button events
      const jtBtn = $('btn-mode-joint');
      const tkBtn = $('btn-mode-task');
      if (jtBtn) jtBtn.addEventListener('click', () => switchControlMode('joint'));
      if (tkBtn) tkBtn.addEventListener('click', () => switchControlMode('task'));

      const ikBtn = $('btn-send-ik');
      if (ikBtn) ikBtn.addEventListener('click', sendTaskIK);

      const homeBtn = $('btn-home');
      if (homeBtn) homeBtn.addEventListener('click', homeRobot);

      const initBtn = $('btn-init');
      if (initBtn) initBtn.addEventListener('click', initSimulation);

      // Load 3D after joint info arrives
      const origConnectStateWS = connectStateWS;
      // Inject URDF loading after joint info
      const origLoadJointInfo = loadJointInfo;
      loadJointInfo = async function () {
        await origLoadJointInfo();
        await loadURDF();
      };
    },

    // Utilities exposed for external use
    radToDeg,
    degToRad,
    apiGet,
    apiPost,
  };

})();

// ---- Bootstrap ----
window.addEventListener('DOMContentLoaded', () => App.init());