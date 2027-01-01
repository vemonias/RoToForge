; Inno Setup script. windows.ps1 passes Stage and Version.
[Setup]
AppId={{6B3C9B0E-5D0F-4C57-9C55-7C1B4A6E2F11}
AppName=RotoForge
AppVersion={#Version}
DefaultDirName={autopf}\RotoForge
DefaultGroupName=RotoForge
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputBaseFilename=RotoForge-{#Version}-windows-x64-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\rotoforge.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[InstallDelete]
; An update must not leave libraries of the version before it behind.
Type: files; Name: "{app}\*.dll"

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\RotoForge"; Filename: "{app}\rotoforge.exe"
Name: "{autodesktop}\RotoForge"; Filename: "{app}\rotoforge.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\rotoforge.exe"; Description: "{cm:LaunchProgram,RotoForge}"; Flags: nowait postinstall skipifsilent
; The app starts this setup to update itself, and asks to be opened again.
Filename: "{app}\rotoforge.exe"; Flags: nowait runasoriginaluser; Check: Relaunch

[Code]
function Relaunch: Boolean;
begin
  Result := WizardSilent and (ExpandConstant('{param:RELAUNCH|0}') = '1');
end;
