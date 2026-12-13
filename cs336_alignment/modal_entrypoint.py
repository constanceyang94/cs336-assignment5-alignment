from cs336_alignment.modal_utils import app, submit_commands

@app.local_entrypoint()
def main():
    commands = [
        [
            "python",
            "-u",
            "scripts/evaluation_script.py",
        ]
    ]
    submit_commands(commands)
    
if __name__ == "__main__":
    main()