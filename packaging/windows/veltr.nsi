; Veltr installer for Windows (NSIS). Built by packaging/build.py:
;   makensis /DVERSION=0.1.0 /DVIVERSION=0.1.0.0 /DSRC=<PyInstaller folder> /DOUTFILE=<setup.exe> veltr.nsi
;
; One-click and per-user, like the install scripts expect: it installs to %LOCALAPPDATA%\Programs\Veltr,
; needs no administrator rights and changes no system settings. /S installs silently (install.ps1 and
; the in-app updater use it). Program files from an earlier version are replaced; settings, caches and
; projects live elsewhere and are never touched, also on uninstall.

Unicode true
!ifndef VERSION
  !error "Pass /DVERSION=x.y.z"
!endif
!ifndef SRC
  !error "Pass /DSRC=<folder made by PyInstaller>"
!endif
!ifndef VIVERSION
  !define VIVERSION "0.0.0.0"
!endif
!ifndef OUTFILE
  !define OUTFILE "Veltr-${VERSION}-win-x64-setup.exe"
!endif

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Veltr"
!define UNINSTALLER "Uninstall Veltr.exe"

!include "MUI2.nsh"
!include "FileFunc.nsh"

Name "Veltr"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\Veltr"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64
ManifestDPIAware true
BrandingText "Veltr ${VERSION}"
ShowInstDetails nevershow
ShowUninstDetails nevershow

VIProductVersion "${VIVERSION}"
VIAddVersionKey "ProductName" "Veltr"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "Veltr ${VERSION} setup"
VIAddVersionKey "CompanyName" "Veltr contributors"
VIAddVersionKey "LegalCopyright" "Copyright (c) 2026 Veltr contributors"

!define MUI_ICON "..\icons\icon.ico"
!define MUI_UNICON "..\icons\icon.ico"
!define MUI_INSTFILESPAGE_COLORS "E4E7EA 1D2126"
!define MUI_INSTFILESPAGE_PROGRESSBAR "smooth"
!define MUI_FINISHPAGE_NOAUTOCLOSE
!define MUI_FINISHPAGE_TITLE "Veltr ${VERSION} is installed"
!define MUI_FINISHPAGE_TEXT "Open it from the Start menu or the desktop shortcut. Updates install from Settings, Updates inside Veltr."
!define MUI_FINISHPAGE_RUN "$INSTDIR\Veltr.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Open Veltr now"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; Veltr holds the named mutex Local\VeltrAppRunning while it runs (see veltr/__main__.py).
!macro CHECK_RUNNING un
Function ${un}CheckRunning
  retry:
    System::Call 'kernel32::OpenMutexW(i 0x00100000, i 0, w "Local\VeltrAppRunning") p .r0'
    StrCmp $0 0 done
    System::Call 'kernel32::CloseHandle(p r0)'
    IfSilent 0 ask
      SetErrorLevel 2
      Quit
  ask:
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Veltr is open. Quit it, then choose Retry." IDRETRY retry
    Quit
  done:
FunctionEnd
!macroend
!insertmacro CHECK_RUNNING ""
!insertmacro CHECK_RUNNING "un."

Var FirstInstall

Function .onInit
  Call CheckRunning
  StrCpy $FirstInstall "1"
  ReadRegStr $1 HKCU "${UNINST_KEY}" "DisplayVersion"
  StrCmp $1 "" +2
    StrCpy $FirstInstall "0"
FunctionEnd

Section "Veltr" SecMain
  SetOutPath "$INSTDIR"
  ; replace the program files of an earlier version completely, so no stale module stays behind
  RMDir /r "$INSTDIR\_internal"
  Delete "$INSTDIR\Veltr.exe"
  Delete "$INSTDIR\veltr-cli.exe"
  ; The program files first and the two programs last. Started from a half-copied folder (by its shortcut,
  ; while an update installs), Veltr.exe stops with "No module named 'veltr'"; this way there is no
  ; Veltr.exe to start until everything it needs is in place. packaging/build.py checks that the
  ; PyInstaller folder holds nothing else.
  File /r "${SRC}\_internal"
  File "${SRC}\veltr-cli.exe"
  File "${SRC}\Veltr.exe"
  WriteUninstaller "$INSTDIR\${UNINSTALLER}"

  CreateShortcut "$SMPROGRAMS\Veltr.lnk" "$INSTDIR\Veltr.exe" "" "$INSTDIR\Veltr.exe" 0 SW_SHOWNORMAL "" "Veltr engineering and vehicle simulation"
  ; the desktop shortcut only on the first install, so a deleted one doesn't come back with every update
  StrCmp $FirstInstall "1" 0 +2
    CreateShortcut "$DESKTOP\Veltr.lnk" "$INSTDIR\Veltr.exe" "" "$INSTDIR\Veltr.exe" 0

  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "Veltr"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "Veltr contributors"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\Veltr.exe,0"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\${UNINSTALLER}"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\${UNINSTALLER}" /S'
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "https://github.com/eetwasherealongtimeago-wq/Veltr"
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${UNINST_KEY}" "EstimatedSize" "$0"
SectionEnd

Function un.onInit
  Call un.CheckRunning
FunctionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\Veltr.lnk"
  Delete "$DESKTOP\Veltr.lnk"
  RMDir /r "$INSTDIR\_internal"
  Delete "$INSTDIR\Veltr.exe"
  Delete "$INSTDIR\veltr-cli.exe"
  Delete "$INSTDIR\${UNINSTALLER}"
  RMDir "$INSTDIR"
  ; only remove the registration if it points at this copy (a kept previous version has its own uninstaller)
  ReadRegStr $0 HKCU "${UNINST_KEY}" "InstallLocation"
  StrCmp $0 "$INSTDIR" 0 +2
    DeleteRegKey HKCU "${UNINST_KEY}"
SectionEnd
