# BoBot 1.1.1 - Build 0033 (Preview)

BoBot plays Clash of Clans for you on an Android emulator on your Windows PC. It sees the game through screenshots and taps through ADB, and it only taps when it has recognised what is on screen.

Each run of a worker:

1. Checks your Home Village and resources, then makes 1-5 attacks with an E-Drag or Dragon army (3 by default).
2. Optionally visits the Builder Base for its own attacks, collects resources, and returns.
3. Switches to your next game account (up to six per emulator), or rests and starts again.

You can run up to three workers at once, each on its own emulator instance.

This is a preview build. Watch the first runs and read the Known limitations below.

See `CHANGELOG.md` in this folder for what changed in each build.

## What you need

- Windows 10 or 11, 64-bit.
- Python 3.13, 64-bit, from python.org. During install, tick "Add python.exe to PATH" or keep the "py" launcher.
- An Android emulator. Tested with LDPlayer 14.0.39.0 and MEmu 9.5.5.1. Other versions may work but are not tested.
- Emulator display set to 1600 x 900, landscape. BoBot reads the screen at fixed positions.
- Clash of Clans installed in the emulator and logged in, with your accounts linked to the game's Switch ID.
- The game in English. Some screens, such as Connection Lost, are only recognised in English.
- A Windows OCR language that can read your village names (English is installed on most PCs).
- Internet access for the one-time setup.

## First-time setup

1. Unzip this folder somewhere permanent, for example `C:\BoBot`. Keep it there: your settings and progress are saved inside it.
2. Open PowerShell in this folder (Shift + right-click in the folder, then "Open PowerShell window here") and run these two lines, one at a time:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\Setup-BoBot.ps1
```

   Setup creates a `.venv` folder with Python and the packages BoBot needs, and checks the bundled ADB. When it says "BoBot setup is complete", you are done.

3. Double-click `Open-BoBot-GUI.vbs` to open the Dashboard. (`Start-BoBot-GUI.cmd` does the same, with a console window that shows errors.)

## Starting a worker

1. Start your emulator and wait for Android to load.
2. In the Dashboard, open **Emulator Settings**, click **Scan**, and **Assign...** an instance shown as **Online** to Worker 1. Each worker needs its own instance.
   - LDPlayer: make extra instances with **Clone/Copy** of a working instance, not **New instance**. New instances often show "ADB unavailable".
3. Select the **Worker 1** tab. In **Attack Settings**, choose the army and loot settings for each account slot.
4. Leave Clash of Clans at the Home Village and click **Start**.

**Pause** waits until the worker is between attacks or visits. **Stop** saves progress, so the next start continues where it stopped instead of repeating attacks.

`Run-BoBot.ps1` is a console launcher for Worker 1 only. It checks Python, ADB, the game and the display, then asks you to type `START`. Most people should use the Dashboard.

## How BoBot finds your accounts

- On **Start**, BoBot opens the game's **Switch ID** list and reads the village names of up to six linked accounts. Nothing is typed in by you, and no names are built into BoBot.
- Each name gets a numbered slot with its own settings and progress. **Accounts** shows the slots; untick **Enabled** to skip an account. **Start with account** picks where the next start begins.
- After switching, BoBot checks the village name in the top-left corner on two fresh screenshots before it farms, so it never plays the wrong account.
- The first time it recognises an account by reading the name, it saves the name's shape as `name_shape.png` in that account's folder. Later switches compare that saved shape first, which is quicker and does not depend on reading the text.

## Your data on this PC

These folders appear after the first run. They are private: do not share them.

| Folder | Contents |
|---|---|
| `workers\worker_1\` (and `worker_2`, `worker_3`) | That worker's account profiles, settings, progress, `bot.log`, and screenshots |
| `workers\worker_N\profiles\account_N\` | One account: `account_state.json` (settings and progress) and `name_shape.png` |
| `workers\worker_N\screenshots\` | Screens saved when something was unclear, for example in `debug\` |
| `shared\` | Emulator assignments shared by all workers |
| `.venv\` | Python created by Setup. Delete it and run Setup again to repair it |

- Deleting a `name_shape.png` is always safe: BoBot learns it again on the next switch to that account.
- Deleting a whole `workers\worker_N` folder also works, but that worker's settings, attack choices and saved progress are lost. The account list is read again on the next start.
- When you update BoBot, copy your `workers` and `shared` folders into the new folder to keep your settings.

## Reading the log

Each worker's Activity Log shows its output, and `workers\worker_N\bot.log` keeps it. Useful lines:

| Log line | Meaning |
|---|---|
| `[ACCOUNT ROSTER] Verified N Switch ID accounts` | The account list was read from Switch ID. |
| `Verified account_N by its Home Village name` | The village name was read and matched. |
| `Saved the name shape of account_N` | The name's shape was learned for later switches. |
| `Verified account_N by its saved name shape` | The account was recognised by its saved shape. |
| `Account name did not uniquely match the expected roster` | The village name could not be confirmed. BoBot restarts the game and checks again (about 90 seconds). The line just before it lists what OCR read. |
| `Roster OCR did not stabilize` | The Switch ID list could not be read. A screenshot is saved in `screenshots\debug\`. |

## Common problems

- **"Run Setup-BoBot.ps1 in this folder before opening the GUI"**: Setup has not finished. Run it again and read any error it shows.
- **"Python 3.13 (64-bit) was not found"**: install 64-bit Python 3.13, then run Setup again.
- **Emulator shows Offline or ADB unavailable**: start the emulator first. For LDPlayer, use a cloned instance (see Starting a worker).
- **Taps land in the wrong place, or nothing is recognised**: set the emulator display to 1600 x 900.
- **MEmu account switching fails**: keep the MEmu window open and not minimised while switching.
- **An account keeps failing its name check**: delete that account's `name_shape.png` so it is learned again, and send the `bot.log` lines and the saved screenshot to whoever gave you BoBot.
- **Two BoBot windows or workers on one emulator**: not allowed. Give every worker its own instance.

## Known limitations

- Preview build. The latest account name check, with saved name shapes, has passed offline tests but has not been tested in live play yet.
- Running three workers at the same time has not been tested in live play.
- Clan Capital gold collection has not been confirmed in live play.
- Research and pet times on the Dashboard may show Unknown, and have not been compared with the game.
- Event troops are deployed when available. Event spells are not supported.
- Use BoBot at your own risk. Automating the game may break its terms of service.
