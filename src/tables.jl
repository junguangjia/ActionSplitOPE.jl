# Plain CSV in and out (no extra packages).

fmt(x::Missing) = ""
fmt(x::Nothing) = ""
fmt(x::Bool) = x ? "true" : "false"
fmt(x::AbstractFloat) = string(x)
fmt(x) = string(x)

"Writes rows (dictionaries) to a CSV file with the given column order."
function write_table(path::AbstractString, rows::AbstractVector, cols::AbstractVector{<:AbstractString})
    open(path, "w") do io
        println(io, join(cols, ","))
        for r in rows
            println(io, join((fmt(get(r, c, missing)) for c in cols), ","))
        end
    end
end

"Reads a CSV written by `write_table` into a vector of Dict{String,String}."
function read_table(path::AbstractString)
    lines = readlines(path)
    cols = split(lines[1], ",")
    return [Dict(String(c) => String(v) for (c, v) in zip(cols, split(l, ","; keepempty = true))) for l in lines[2:end] if !isempty(l)]
end
