# The look and hidden setup every demo shares. record.sh sets ORAGON_DEMO_DIR
# to a folder with a fresh virtual environment, `pip install oragon`, and the
# scripts from demos/. Each tape sets its own Output and Height first.

Set Shell "bash"
Set FontSize 16
Set Width 1100
Set Padding 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms
Set WaitTimeout 5m
Set WaitPattern /^\$\s*$/

Hide
Type 'cd "$ORAGON_DEMO_DIR" && . .venv/bin/activate && export PS1="$ " && clear'
Enter
Wait
Show
