const { app, BrowserWindow, screen, shell } = require('electron');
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

// Interpreter and packages shipped inside the installer (scripts/prepare_python_runtime.js).
const RUNTIME_ROOT = app.isPackaged
  ? path.join(process.resourcesPath, 'runtime')
  : path.join(__dirname, 'runtime');

function bundledPython() {
  try {
    const manifest = JSON.parse(fs.readFileSync(path.join(RUNTIME_ROOT, 'runtime-manifest.json'), 'utf8'));
    const executable = path.join(RUNTIME_ROOT, manifest.interpreter);
    return fs.existsSync(executable) ? executable : null;
  } catch {
    return null;
  }
}

function getPythonPath() {
  // An explicit override wins: it is how someone points the app at an environment with
  // AutoGluon, H2O and Lale, which the installer does not carry.
  const override = (process.env.AUTOMLOPS_PYTHON || '').trim();
  if (override) return { executable: override, source: 'AUTOMLOPS_PYTHON' };

  // A source checkout uses its own venv before a runtime/ left over from packaging.
  const venvPath = os.platform() === 'win32'
    ? path.join(__dirname, 'venv', 'Scripts', 'python.exe')
    : path.join(__dirname, 'venv', 'bin', 'python');
  if (fs.existsSync(venvPath)) return { executable: venvPath, source: 'venv' };

  const bundled = bundledPython();
  if (bundled) return { executable: bundled, source: 'bundled' };

  return { executable: os.platform() === 'win32' ? 'python' : 'python3', source: 'system' };
}

// The app writes mlflow.db, models/, data_lake/ and tmp/ to its working directory. The folder
// of an installed app may be read-only and is replaced by every update, so the installed app
// works in a per-user folder instead. A source checkout keeps using the checkout.
function workspaceRoot() {
  if (!app.isPackaged) return __dirname;
  const workspace = path.join(app.getPath('userData'), 'workspace');
  fs.mkdirSync(path.join(workspace, '.streamlit'), { recursive: true });
  // Streamlit reads its settings from the working directory.
  fs.copyFileSync(path.join(__dirname, '.streamlit', 'config.toml'), path.join(workspace, '.streamlit', 'config.toml'));
  return workspace;
}

// Check up front that the interpreter exists and can import Streamlit; otherwise the window
// would retry for a minute and then show a generic error with no hint of the cause. Returns
// null when fine, else a readable reason.
function checkPython({ executable, source }) {
  const probe = spawnSync(executable, ['-c', 'import streamlit'], { encoding: 'utf8', timeout: 120000 });
  if (probe.status === 0) return null;
  const detail = (probe.error ? probe.error.message : (probe.stderr || '').trim().split('\n').pop());
  if (source === 'bundled') {
    return `The Python that came with the app does not work (${detail}). Install the app again.`;
  }
  if (probe.error || probe.status === null) {
    return `Python was not found ("${executable}"). Install Python 3.13, or set AUTOMLOPS_PYTHON to its path.`;
  }
  return `Streamlit is not installed for "${executable}" (${detail}). Run: pip install -r requirements.txt`;
}

function showErrorPage(reason) {
  if (!mainWindow) return;
  mainWindow.loadFile(path.join(__dirname, 'error_loading.html'), {
    query: { reason: reason || '', port: String(pyPort) },
  }).catch((e) => console.error('Failed to load error_loading.html:', e));
}

function createPythonProcess() {
  const python = getPythonPath();
  const pythonExecutable = python.executable;
  console.log(`Python (${python.source}): ${pythonExecutable}`);
  const scriptPath = path.join(__dirname, 'app.py');

  startupError = checkPython(python);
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
  const env = {
    ...process.env,
    IS_ELECTRON_APP: 'true',
    PYTHONUNBUFFERED: '1',
    PYTHONUTF8: '1',
    // The sources stay in the app folder while the process runs in the workspace.
    PYTHONPATH: [__dirname, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    // Installed sources may be read-only, and bytecode files would survive an update.
    ...(app.isPackaged ? { PYTHONDONTWRITEBYTECODE: '1' } : {}),
  };

  // No shell: an install path with a space (C:\Program Files, a user name) would be split.
  pythonProcess = spawn(pythonExecutable, [
    '-m', 'streamlit', 'run', scriptPath,
    '--server.port', pyPort.toString(),
    '--server.headless', 'true',
    // config.toml accepts any origin for hosted demos; here another site must not reach the app.
    '--server.enableCORS', 'true',
    '--server.address', '127.0.0.1'
  ], { 
    cwd: workspaceRoot(),
    env,
  });

  pythonProcess.on('error', (error) => {
    startupError = `Python could not be started: ${error.message}`;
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

  // Links open in the system browser, and only web links do: a file: or custom scheme handed
  // to openExternal can start local programs.
  const openOutside = (url) => {
    if (/^https?:\/\//i.test(url)) shell.openExternal(url);
  };
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    openOutside(url);
    return { action: 'deny' };
  });
  // The window only ever shows the local app and its own error page.
  mainWindow.webContents.on('will-navigate', (event, url) => {
    let target = null;
    try {
      target = new URL(url);
    } catch { /* handled as a foreign address */ }
    if (target && target.origin === uiUrl) return;
    event.preventDefault();
    openOutside(url);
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
      if (retries < 60) {
        setTimeout(() => loadUrlWithRetry(retries + 1), 1000);
      } else {
        showErrorPage('The Studio server did not answer within 60 seconds.');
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
