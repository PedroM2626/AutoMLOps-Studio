const { app, BrowserWindow, screen } = require('electron');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const os = require('os');
const fs = require('fs');
const net = require('net');

let mainWindow;
let pythonProcess = null;
let startupError = null;

// Configuration
const PREFERRED_PORT = 8501;
let pyPort = PREFERRED_PORT;
let uiUrl = `http://127.0.0.1:${pyPort}`;

// The port used to be fixed at 8501. If something already held it - a browser session of
// this same app, or a Streamlit left running by an earlier crash - the child could not
// bind and the window gave up after 20 retries and showed its error page.
function findPort(preferred) {
  return new Promise((resolve) => {
    const probe = net.createServer();
    probe.once('error', () => resolve(null));
    probe.listen(preferred, '127.0.0.1', () => probe.close(() => resolve(preferred)));
  }).then((free) => free !== null ? free : new Promise((resolve) => {
    const any = net.createServer();
    any.once('error', () => resolve(preferred));
    any.listen(0, '127.0.0.1', () => {
      // address() is null once the socket closes, so read the port first
      const { port } = any.address();
      any.close(() => resolve(port));
    });
  }));
}

function getPythonPath() {
  // An explicit override wins, so installers can point at any interpreter.
  const override = (process.env.AUTOMLOPS_PYTHON || '').trim();
  if (override) {
    console.log(`Using AUTOMLOPS_PYTHON: ${override}`);
    return override;
  }

  // Check for virtual environment first
  const venvPath = os.platform() === 'win32' 
    ? path.join(__dirname, 'venv', 'Scripts', 'python.exe')
    : path.join(__dirname, 'venv', 'bin', 'python');

  if (fs.existsSync(venvPath)) {
    console.log(`Using virtual environment python: ${venvPath}`);
    return venvPath;
  }

  // Fallback to system python
  const pythonCmd = os.platform() === 'win32' ? 'python' : 'python3';
  console.log(`Using system python: ${pythonCmd}`);
  return pythonCmd;
}

// The installers do not bundle Python, so check up front that the interpreter exists and
// can import Streamlit; otherwise the window would retry for 20 seconds and then show a
// generic error with no hint of the cause. Returns null when fine, else a readable reason.
function checkPython(pythonExecutable) {
  const probe = spawnSync(pythonExecutable, ['-c', 'import streamlit'], {
    shell: os.platform() === 'win32',
    encoding: 'utf8',
    timeout: 60000,
  });
  if (probe.error || probe.status === null) {
    return `Python was not found ("${pythonExecutable}"). Install Python 3.13, or set AUTOMLOPS_PYTHON to its path.`;
  }
  if (probe.status !== 0) {
    const detail = (probe.stderr || '').trim().split('\n').pop();
    return `Streamlit is not installed for "${pythonExecutable}" (${detail}). Run: pip install -r requirements.txt`;
  }
  return null;
}

function showErrorPage(reason) {
  if (!mainWindow) return;
  mainWindow.loadFile(path.join(__dirname, 'error_loading.html'), {
    query: { reason: reason || '', port: String(pyPort) },
  }).catch((e) => console.error('Failed to load error_loading.html:', e));
}

function createPythonProcess() {
  const pythonExecutable = getPythonPath();
  const scriptPath = path.join(__dirname, 'app.py');

  startupError = checkPython(pythonExecutable);
  if (startupError) {
    console.error(startupError);
    return;
  }
  
  // Verify script existence
  if (!fs.existsSync(scriptPath)) {
    console.error(`Error: Script not found at ${scriptPath}`);
    return;
  }

  console.log(`Starting Python process: ${pythonExecutable} -m streamlit run ${scriptPath}`);

  // Set environment variable for Hybrid Rendering detection
  const env = { ...process.env, IS_ELECTRON_APP: 'true', PYTHONUNBUFFERED: '1' };

  // Use shell: true on Windows to help resolve commands
  pythonProcess = spawn(pythonExecutable, [
    '-m', 'streamlit', 'run', scriptPath,
    '--server.port', pyPort.toString(),
    '--server.headless', 'true',
    '--server.address', '127.0.0.1'
  ], { 
    env,
    shell: os.platform() === 'win32' // Important for command resolution on Windows
  });

  pythonProcess.stdout.on('data', (data) => {
    console.log(`[Python]: ${data}`);
  });

  pythonProcess.stderr.on('data', (data) => {
    const message = data.toString();
    // Streamlit and some libraries send normal info to stderr
    if (message.includes('ERROR') || message.includes('Exception') || message.includes('Traceback')) {
        console.error(`[Python Error]: ${message}`);
    } else {
        console.log(`[Python Info]: ${message}`);
    }
  });

  pythonProcess.on('close', (code) => {
    console.log(`Python process exited with code ${code}`);
  });
}

function createWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;
  const iconPath = path.join(__dirname, 'assets/icon.png');

  mainWindow = new BrowserWindow({
    width: Math.floor(width * 0.9),
    height: Math.floor(height * 0.9),
    webPreferences: {
      preload: path.join(__dirname, 'electron-preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
    },
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    title: "AutoMLOps Studio"
  });

  // Load the Streamlit URL
  // We use a retry mechanism to wait for the server
  const loadUrlWithRetry = (retries = 0) => {
    if (startupError) {
      showErrorPage(startupError);
      return;
    }
    // Simple fetch check or just loadURL and handle fail
    mainWindow.loadURL(uiUrl).catch((err) => {
      console.log(`Server not ready, retrying... (${retries})`);
      if (retries < 20) {
        setTimeout(() => loadUrlWithRetry(retries + 1), 1000);
      } else {
        showErrorPage('The Studio server did not answer within 20 seconds.');
      }
    });
  };

  loadUrlWithRetry();

  mainWindow.on('closed', function () {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  pyPort = await findPort(PREFERRED_PORT);
  uiUrl = `http://127.0.0.1:${pyPort}`;
  console.log(`Serving the Studio UI on port ${pyPort}`);
  createPythonProcess();
  createWindow();

  app.on('activate', function () {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', function () {
  if (process.platform !== 'darwin') app.quit();
});

app.on('will-quit', () => {
  if (pythonProcess) {
    if (os.platform() === 'win32') {
        spawn("taskkill", ["/pid", pythonProcess.pid, '/f', '/t']);
    } else {
        pythonProcess.kill('SIGTERM');
    }
  }
});
