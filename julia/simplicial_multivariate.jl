# Run with --project=julia/SimplicialTS; no compiled sysimage is required.
using SimplicialTS
using HDF5
using ArgParse
using Statistics

function main(args)
    settings = ArgParseSettings(description="Compute scaffold and violating-triangle time series.")
    @add_arg_table! settings begin
        "filename"
            help = "Input .txt (time x ROI) or .mat (ROI x time; one matrix)."
            required = true
        "-s", "--scaffold_name"
            help = "Scaffold output prefix; .hd5 is appended."
            required = true
        "-o", "--violating_triangles_name"
            help = "Triangle output prefix; .hd5 is appended."
            required = true
        "-f", "--flag_scaffold"
            help = "1: frequency scaffold; 2: persistence scaffold."
            arg_type = Int
            default = 1
        "-t", "--time"
            help = "Inclusive 1-based first/last time points; last=0 means all."
            nargs = 2
            arg_type = Int
            default = [1, 0]
        "-w", "--wasserstein"
            help = "Use Wasserstein instead of the source sliced-Wasserstein indicator."
            action = :store_true
    end
    options = parse_args(args, settings)
    flag = options["flag_scaffold"]
    flag in (1, 2) || error("flag_scaffold must be 1 or 2")
    filename = options["filename"]
    isfile(filename) || error("Input file not found: $filename")
    lowercase(splitext(filename)[2]) in (".txt", ".mat") || error("Expected .txt or .mat")
    data = load_data(filename)
    size(data, 1) >= 3 && size(data, 2) >= 2 || error("Need >=3 ROIs and >=2 time points")
    all(isfinite, data) || error("Input contains non-finite values")
    all(std(data; dims=2, corrected=false) .> 0) || error("Each ROI must have nonzero temporal variance")
    first_t, last_t = options["time"]
    last_t = last_t == 0 ? size(data, 2) : last_t
    1 <= first_t <= last_t <= size(data, 2) || error("Invalid time interval")
    scaffold_path = options["scaffold_name"] * ".hd5"
    triangle_path = options["violating_triangles_name"] * ".hd5"
    abspath(scaffold_path) != abspath(triangle_path) || error("Outputs must be distinct")
    mkpath(dirname(abspath(scaffold_path)))
    mkpath(dirname(abspath(triangle_path)))
    structure = create_data_structure(data)
    # Serial writes avoid concurrent access to the same HDF5 handles.
    h5open(scaffold_path, "w") do scaffold_file
        h5open(triangle_path, "w") do triangle_file
            for t in first_t:last_t
                simplices = create_simplicial_complex(structure, t)
                indicators = fix_violations_and_compute_complexity(
                    simplices, t, structure, scaffold_file, flag,
                    triangle_file, 1, Int(options["wasserstein"]))
                println(join(indicators, ' '))
            end
        end
    end
end

main(ARGS)
