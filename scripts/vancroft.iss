#ifndef MyAppVersion
  #define MyAppVersion "2.0.0"
#endif

[Setup]
AppId={{8E3C6C22-41B8-4D9A-9D0E-2F8A1C7B5E10}
AppName=Vancroft
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\Vancroft
DefaultGroupName=Vancroft
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=Vancroft-v{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=force
RestartApplications=yes
SetupIconFile=..\build\icons\vancroft.ico

[Files]
Source: "..\dist\Vancroft\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Vancroft"; Filename: "{app}\Vancroft.exe"
Name: "{autodesktop}\Vancroft"; Filename: "{app}\Vancroft.exe"

[Run]
Filename: "{app}\Vancroft.exe"; Description: "Launch Vancroft"; Flags: nowait postinstall skipifsilent
