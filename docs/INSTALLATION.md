# Installation

## 1. Install the plugin

Pick the ZIP for your KiCad version from the [releases page](https://github.com/Aightech/flexviz/releases):

| KiCad | File |
|---|---|
| 7, 8, 9, 10 | `flexviz-1.2.0.zip` |
| 11 | `flexviz-1.3.0.zip` |

There are two files because KiCad 11 replaced the plugin system that earlier versions use.

In KiCad, open **Plugin and Content Manager**, click **Install from File...**, select the ZIP, and restart KiCad.

## 2. Install what it needs

### KiCad 7 to 10

The viewer needs PyOpenGL and numpy in the Python that KiCad uses. Run one command, then restart KiCad.

**Windows** (in Command Prompt, run as Administrator; change `10.0` to your version):

```cmd
"C:\Program Files\KiCad\10.0\bin\python.exe" -m pip install PyOpenGL numpy
```

**macOS:**

```bash
/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3 -m pip install PyOpenGL numpy
```

**Linux:**

```bash
sudo apt install python3-opengl python3-numpy      # Debian, Ubuntu
sudo dnf install python3-pyopengl python3-numpy    # Fedora
sudo pacman -S python-opengl python-numpy          # Arch
```

### KiCad 11

1. Open **Preferences > Plugins** and turn on the KiCad API.
2. KiCad downloads what the plugin needs the first time it loads it. The buttons appear when that is finished, which can take a few minutes.

On Linux, KiCad can only download wxPython for 64-bit Intel/AMD systems with Python 3.12 or later. On others, install it yourself and then choose **Recreate Plugin Environment** in **Preferences > Plugins**:

```bash
sudo apt install python3-wxgtk4.0      # Debian, Ubuntu
sudo dnf install python3-wxpython4     # Fedora
sudo pacman -S python-wxpython         # Arch
```

## 3. Check it

The PCB Editor toolbar should show two new buttons, **Create Fold** and **Open Fold Viewer**. On KiCad 7 to 10 they are also under **Tools > External Plugins**.

## Problems

**"Missing packages"**: PyOpenGL or numpy is missing, or was installed into a different Python. The message shows the command to run for the Python that KiCad uses.

**The buttons are missing**: on KiCad 7 to 10, look for `flex_viewer_error.log` in the plugin's folder. On KiCad 11, check that the API is turned on and look at the plugin list in **Preferences > Plugins**.

**Anything else**: please [open an issue](https://github.com/Aightech/flexviz/issues) with your KiCad version, your operating system, and the full error text.

STEP, OBJ and STL export need nothing extra. The [STEP guide](STEP_EXPORT.md) describes an optional second exporter.
