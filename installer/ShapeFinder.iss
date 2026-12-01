#define MyAppName "ShapeFinder"
#define MyAppVersion "0.1.0"
#define MyAppExeName "ShapeFinder.exe"

[Setup]
AppId={{6B9B69D3-26D1-49C3-8AD9-7D5E8F4F0AA1}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=ShapeFinder
DefaultDirName={autopf}\ShapeFinder
DefaultGroupName=ShapeFinder
OutputDir=..\installer-output
OutputBaseFilename=ShapeFinder_Setup
ArchitecturesInstallIn64BitMode=x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\dist\ShapeFinder.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\ShapeFinder"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\ShapeFinder"; Filename: "{app}\{#MyAppExeName}"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Запустить ShapeFinder"; Flags: postinstall nowait skipifsilent
