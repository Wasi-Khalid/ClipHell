#ifndef MyAppVersion
  #define MyAppVersion "2.0.0"
#endif

[Setup]
AppId={{B4A1F97E-2D63-48C0-9F5B-7E31A8C2D490}
AppName=ClipHell
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\ClipHell
DefaultGroupName=ClipHell
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=ClipHell-v{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=force
RestartApplications=yes
SetupIconFile=..\build\icons\cliphell.ico

[Files]
Source: "..\dist\ClipHell\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\ClipHell"; Filename: "{app}\ClipHell.exe"
Name: "{autodesktop}\ClipHell"; Filename: "{app}\ClipHell.exe"

[Run]
Filename: "{app}\ClipHell.exe"; Description: "Launch ClipHell"; Flags: nowait postinstall skipifsilent
