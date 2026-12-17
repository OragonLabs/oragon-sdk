# oragon bench: speed under load at several concurrency levels, on the server record.sh started.

Output ../bench.gif
Set Height 460
Source common.tape

Type "python -m oragon bench --base-url http://127.0.0.1:8080/v1 --concurrency 1,2,4,8"
Enter
Wait
Sleep 5s
