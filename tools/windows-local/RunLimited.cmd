@echo off
rem Logical CPUs 0-19 on the 24-thread machine. Child processes inherit this mask.
start "" /b /wait /affinity FFFFF %*
exit /b %errorlevel%
