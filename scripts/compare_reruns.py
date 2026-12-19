"""Compare fresh sensitivity and robot outputs with the stored, rounded CSVs."""
from pathlib import Path
from hashlib import sha256
root = Path(__file__).resolve().parents[1]
files = {"sensitivity": ("camera_ready_sensitivity", ("seed_metrics.csv", "summary.csv")),
         "robot": ("robot_pilot_v1", ("seed_metrics.csv","summary.csv","protocol_bounds.csv"))}
def main():
    for experiment,(ref,names) in files.items():
        for name in names:
            fresh = root/"reproduced"/experiment/name
            if not fresh.is_file():
                raise SystemExit("Run the two experiments in README.md first. Missing "+str(fresh))
            read = lambda p:p.read_bytes().replace(b"\r\n",b"\n")
            new = read(fresh)
            original = read(root/"results"/ref/name)
            if original != new:
                raise SystemExit("CSV differs at stored precision: "+str(fresh))
            print("MATCH", experiment, name, sha256(new).hexdigest())
if __name__=="__main__":
    main()
