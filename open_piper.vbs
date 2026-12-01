Option Explicit
Dim shell, directory, program, gui, quote
Set shell = CreateObject("WScript.Shell")
directory = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = directory
program = directory & "\.venv\Scripts\python.exe"
gui = directory & "\piper_gui.py"
quote = Chr(34)
shell.Run quote & program & quote & " -X utf8 " & quote & gui & quote & " --capture", 0, False
