Set WshShell = CreateObject("WScript.Shell")
Set Fso = CreateObject("Scripting.FileSystemObject")
WinDir = Fso.GetParentFolderName(WScript.ScriptFullName)
RepoRoot = Fso.GetParentFolderName(Fso.GetParentFolderName(WinDir))
PsScript = RepoRoot & "\scripts\colab_guardian.ps1"
ExtraArgs = ""
If WScript.Arguments.Count > 0 Then
    For i = 0 To WScript.Arguments.Count - 1
        ExtraArgs = ExtraArgs & " " & WScript.Arguments(i)
    Next
End If
Cmd = "powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File """ & PsScript & """" & ExtraArgs
WshShell.Run Cmd, 0, False
