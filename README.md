# BoBot 1.1.1 · Build 0029

This is the clean Windows release folder. It contains the application, required production assets, Android Platform Tools, and the multitouch helper. Runtime profiles, logs, and screenshots are created locally on first run and are not included.

## First-time setup

1. Install 64-bit Python 3.13 for Windows.
2. Open PowerShell in this folder and run these commands separately:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\Setup-BoBot.ps1
```

3. Double-click `Open-BoBot-GUI.vbs` to open the Dashboard.
4. In **Emulator Settings**, assign a distinct installed instance to each worker you plan to use. Start workers only on separate instances.

Currently used emulator versions: LDPlayer 14.0.39.0 and MEmu 9.5.5.1. Other versions may work, but have not been validated in this build.

For each worker, select its starting account, configure Attack Settings, and press **Start**. Keep each worker's account profiles within this release folder. Do not run another BoBot copy against the same emulator instance at the same time.

Python package installation requires internet access.
