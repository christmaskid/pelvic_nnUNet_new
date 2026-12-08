import os
import csv
import argparse

if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="Compute statistics for nnUNet predictions.")
    argparser.add_argument("--pred_dir", type=str, required=True, help="Directory containing all prediction subfolders")
    argparser.add_argument('--recursive', action='store_true', help='Recursively search for prediction files in subdirectories')
    argparser.add_argument("--output_csv", type=str, default="statistics.csv", help="Output CSV file name")
    args = argparser.parse_args()

    output_path = os.path.join(args.pred_dir, args.output_csv)
    # utf-8-sig adds a BOM so Excel detects the CSV as UTF-8.
    with open(output_path, "w", newline="", encoding="utf-8-sig") as output_file:
        result_csv = csv.writer(output_file)

        subfolders = sorted(os.listdir(args.pred_dir))
        if args.recursive:
            subfolders = sorted([os.path.join(dp, f) for dp, dn, filenames in os.walk(args.pred_dir) for f in dn])

        for subfolder in subfolders:
            subfolder_path = os.path.join(args.pred_dir, subfolder)
            if not os.path.isdir(subfolder_path):
                continue
            print("Subfolder:", subfolder, flush=True)

            type_s = set()
            averages_dict = {}
            stdevs_dict = {}
            for csv_file in os.listdir(subfolder_path):
                if not csv_file.startswith("test_km_keep-") or not csv_file.endswith(".csv"):
                    continue

                csv_path = os.path.join(subfolder_path, csv_file)
                with open(csv_path, "r", newline="", encoding="utf-8-sig") as input_file:
                    reader = csv.reader(input_file)
                    header = next(reader)
                    result_csv.writerow([subfolder])
                    result_csv.writerow([csv_file] + header[1:])

                    columns = list(zip(*reader))
                    type_s = set(columns[1])
                    averages_dict = {type_: ["Average", type_] for type_ in type_s}
                    stdevs_dict = {type_: ["Standard Deviation", type_] for type_ in type_s}

                    for col in columns[2:]:
                        col_values = [float(x) for x in col if x]
                        for type_ in type_s:
                            type_indices = [j for j, val in enumerate(columns[1]) if val == type_]
                            type_col_values = [col_values[j] for j in type_indices if j < len(col_values)]
                            avg = sum(type_col_values) / len(type_col_values) if type_col_values else 0
                            stdev = (sum((x - avg) ** 2 for x in type_col_values) / (len(type_col_values)-1)) ** 0.5 if type_col_values else 0
                            averages_dict[type_].append(avg)
                            stdevs_dict[type_].append(stdev)

                for type_ in type_s:
                    averages, stdevs = averages_dict[type_], stdevs_dict[type_]
                    result_csv.writerow(averages)
                    result_csv.writerow(stdevs)
                    result_csv.writerow(["Avg±Stdev", type_] + [
                        f"{avg:.4f}\n±{stdev:.4f}" for avg, stdev in zip(averages[2:], stdevs[2:])
                    ])
            
            result_csv.writerow([])

    print("Statistics computation completed. Results saved in", output_path, flush=True)
    

