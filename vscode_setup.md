# VS Code Setup Guide for Time Series Forecasting Project

## Quick Setup in VS Code

### 1. Open Project in VS Code

```bash
# Navigate to project directory
cd path/to/time-series-forecasting

# Open in VS Code
code .
```

### 2. Install Python Extension

1. Press `Ctrl+Shift+X` (Windows/Linux) or `Cmd+Shift+X` (Mac)
2. Search for "Python"
3. Install the official Microsoft Python extension

### 3. Select Python Interpreter

1. Press `Ctrl+Shift+P` (Windows/Linux) or `Cmd+Shift+P` (Mac)
2. Type "Python: Select Interpreter"
3. Choose your Python 3.8+ interpreter
4. Or create a virtual environment (recommended):

```bash
# In VS Code terminal
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Install Dependencies

Open integrated terminal (`Ctrl+` ` or `View → Terminal`) and run:

```bash
pip install -r requirements.txt
```

## Recommended VS Code Extensions

### Essential
1. **Python** (Microsoft) - Python language support
2. **Pylance** (Microsoft) - Fast Python language server
3. **Jupyter** (Microsoft) - For running .ipynb notebook

### Helpful
4. **Python Indent** - Correct Python indentation
5. **autoDocstring** - Generate docstring templates
6. **Better Comments** - Highlight important comments
7. **Error Lens** - Inline error highlighting

### Install all at once:
Press `Ctrl+Shift+P`, type "Extensions: Show Recommended Extensions"

## VS Code Settings

Create `.vscode/settings.json` in project root:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "python.formatting.blackArgs": ["--line-length", "88"],
    "editor.formatOnSave": true,
    "editor.rulers": [88],
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true,
        ".pytest_cache": true
    },
    "python.analysis.typeCheckingMode": "basic",
    "jupyter.notebookFileRoot": "${workspaceFolder}"
}
```

## Running the Project in VS Code

### Method 1: Using Terminal

```bash
# Open terminal: Ctrl+`
python main.py --no-tune --epochs 30
```

### Method 2: Using Run Configuration

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Run Main (Quick)",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "console": "integratedTerminal",
            "args": ["--no-tune", "--epochs", "30"],
            "justMyCode": true
        },
        {
            "name": "Run Main (Full)",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "console": "integratedTerminal",
            "args": [],
            "justMyCode": true
        },
        {
            "name": "Run Setup",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/setup.py",
            "console": "integratedTerminal"
        }
    ]
}
```

**Usage**:
1. Press `F5` or click "Run → Start Debugging"
2. Select configuration from dropdown
3. View output in integrated terminal

### Method 3: Using Tasks

Create `.vscode/tasks.json`:

```json
{
    "version": "2.0.0",
    "tasks": [
        {
            "label": "Run Quick Test",
            "type": "shell",
            "command": "python",
            "args": ["main.py", "--no-tune", "--epochs", "30"],
            "group": {
                "kind": "build",
                "isDefault": true
            },
            "presentation": {
                "reveal": "always",
                "panel": "new"
            }
        },
        {
            "label": "Run Full Pipeline",
            "type": "shell",
            "command": "python",
            "args": ["main.py"],
            "group": "build",
            "presentation": {
                "reveal": "always",
                "panel": "new"
            }
        },
        {
            "label": "Setup Verification",
            "type": "shell",
            "command": "python",
            "args": ["setup.py"],
            "group": "test"
        }
    ]
}
```

**Usage**:
- Press `Ctrl+Shift+B` to run default task
- Press `Ctrl+Shift+P` → "Tasks: Run Task" for other tasks

## Working with Jupyter Notebook

### Open exploration.ipynb

1. Click on `exploration.ipynb` in explorer
2. Select kernel (your venv Python interpreter)
3. Run cells with `Shift+Enter`

### Useful Shortcuts
- `Shift+Enter`: Run cell and move to next
- `Ctrl+Enter`: Run cell
- `Alt+Enter`: Run cell and insert below
- `A`: Insert cell above
- `B`: Insert cell below
- `DD`: Delete cell
- `M`: Change to markdown
- `Y`: Change to code

## Debugging Tips

### Set Breakpoints
1. Click left of line number to set breakpoint (red dot)
2. Press `F5` to start debugging
3. Use debug toolbar to step through code

### Debug Configuration for Specific Module

Add to `launch.json`:

```json
{
    "name": "Debug Data Loader",
    "type": "python",
    "request": "launch",
    "module": "data_loader",
    "console": "integratedTerminal"
}
```

### Inspect Variables
- Hover over variables while debugging
- Use "Variables" panel in debug sidebar
- Add variables to "Watch" panel

## Code Navigation

### Useful Commands
- `Ctrl+P`: Quick file open
- `Ctrl+Shift+O`: Go to symbol in file
- `F12`: Go to definition
- `Alt+F12`: Peek definition
- `Shift+F12`: Find all references
- `F2`: Rename symbol

### Multi-cursor Editing
- `Alt+Click`: Add cursor
- `Ctrl+Alt+Down/Up`: Add cursor above/below
- `Ctrl+D`: Select next occurrence

## Git Integration

### Initialize Repository

```bash
# In terminal
git init
git add .
git commit -m "Initial commit"
```

### Source Control Panel
1. Click Source Control icon (`Ctrl+Shift+G`)
2. Stage changes
3. Write commit message
4. Click ✓ to commit

### Create .gitignore

```bash
# VS Code will suggest this
checkpoints/
plots/
results/
data/
__pycache__/
*.pyc
.ipynb_checkpoints/
venv/
.vscode/
```

## Terminal Tips

### Multiple Terminals
- New terminal: `Ctrl+Shift+` `
- Split terminal: Click split icon
- Switch terminal: Dropdown in terminal panel

### Run Commands
```bash
# Quick test
python main.py --no-tune --epochs 10

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# View results
cat results/evaluation_report.txt

# Generate plots
python main.py --no-tune --epochs 30

# Open plot
code plots/predictions_comparison.png
```

## Useful Snippets

Create `.vscode/python.code-snippets`:

```json
{
    "PyTorch Model Forward": {
        "prefix": "ptforward",
        "body": [
            "def forward(self, x: torch.Tensor) -> torch.Tensor:",
            "    \"\"\"",
            "    Forward pass.",
            "    ",
            "    Args:",
            "        x: Input tensor",
            "    ",
            "    Returns:",
            "        Output tensor",
            "    \"\"\"",
            "    $0",
            "    return x"
        ]
    },
    "Matplotlib Figure": {
        "prefix": "pltfig",
        "body": [
            "plt.figure(figsize=(${1:12}, ${2:6}))",
            "plt.plot(${3:data})",
            "plt.xlabel('${4:X Label}')",
            "plt.ylabel('${5:Y Label}')",
            "plt.title('${6:Title}', fontsize=14, fontweight='bold')",
            "plt.grid(True, alpha=0.3)",
            "plt.show()"
        ]
    }
}
```

## Workspace Layout

### Recommended Layout
1. **Explorer** (left): File navigation
2. **Editor** (center): Code editing
3. **Terminal** (bottom): Command execution
4. **Output** (bottom): Program output

### Save Layout
`View → Appearance → Save Layout`

## Performance Optimization

### Exclude Large Folders

In `settings.json`:
```json
{
    "files.watcherExclude": {
        "**/checkpoints/**": true,
        "**/data/**": true,
        "**/plots/**": true
    }
}
```

### Disable Telemetry
```json
{
    "telemetry.telemetryLevel": "off"
}
```

## Keyboard Shortcuts Reference

### Essential
- `Ctrl+P`: Quick Open
- `Ctrl+Shift+P`: Command Palette
- `Ctrl+` ` `: Toggle Terminal
- `Ctrl+B`: Toggle Sidebar
- `Ctrl+\`: Split Editor
- `Ctrl+W`: Close Editor
- `Ctrl+K Ctrl+S`: Keyboard Shortcuts

### Code Editing
- `Ctrl+/`: Toggle Comment
- `Alt+Up/Down`: Move Line
- `Shift+Alt+Up/Down`: Copy Line
- `Ctrl+Shift+K`: Delete Line
- `Ctrl+]`: Indent
- `Ctrl+[`: Outdent

### Running Code
- `F5`: Start Debugging
- `Ctrl+F5`: Run Without Debugging
- `Shift+F5`: Stop Debugging
- `F10`: Step Over
- `F11`: Step Into
- `Shift+F11`: Step Out

## Troubleshooting in VS Code

### Problem: Import Errors
**Solution**: Select correct Python interpreter
```
Ctrl+Shift+P → Python: Select Interpreter
```

### Problem: Linting Errors
**Solution**: Install linting tools
```bash
pip install flake8 pylint black
```

### Problem: Jupyter Not Working
**Solution**: Install Jupyter extension and ipykernel
```bash
pip install ipykernel jupyter
```

### Problem: Terminal Not Activating venv
**Solution**: Set execution policy (Windows PowerShell)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Quick Command Reference

```bash
# Setup
python setup.py

# Quick test
python main.py --no-tune --epochs 30

# Full run
python main.py

# View help
python main.py --help

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# Install additional package
pip install package_name

# Update requirements
pip freeze > requirements.txt

# Run notebook
jupyter notebook exploration.ipynb
```

## VS Code Remote Development

### SSH Remote Development
1. Install "Remote - SSH" extension
2. Connect to remote server
3. Run project on powerful server
4. Edit locally, execute remotely

### WSL (Windows Subsystem for Linux)
1. Install "Remote - WSL" extension
2. Open project in WSL
3. Better compatibility with Linux-specific packages

## Final Checklist

- [ ] Python extension installed
- [ ] Python interpreter selected
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Setup verified (`python setup.py`)
- [ ] Can run quick test (`python main.py --no-tune --epochs 10`)
- [ ] Terminal working
- [ ] Jupyter notebook opens
- [ ] Git initialized (optional)
- [ ] Launch configurations set up
- [ ] Comfortable with navigation shortcuts

## Need Help?

### VS Code Resources
- Official Docs: https://code.visualstudio.com/docs
- Python in VS Code: https://code.visualstudio.com/docs/python
- Keyboard Shortcuts: `Ctrl+K Ctrl+R`

### Project Resources
- README.md: Full documentation
- QUICK_START.md: Quick reference
- PROJECT_SUMMARY.md: Technical details

---

**Happy Coding in VS Code!** 🚀

For issues specific to this project, check the troubleshooting section in README.md
