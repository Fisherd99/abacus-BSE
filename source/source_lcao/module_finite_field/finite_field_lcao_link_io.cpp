#include "finite_field_lcao_link_io.h"

#include "source_base/fs_compat.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hamilt
{

namespace
{

using Complex = std::complex<double>;

const char* const metadata_magic = "ABACUS_FINITE_FIELD_LCAO_LINK_CACHE";
const char* const data_magic = "ABACUS_FINITE_FIELD_LCAO_LINK_DATA";
const char* const header_end = "end_header";
const int cache_version = 1;
const unsigned long long fnv_offset = 14695981039346656037ULL;
const unsigned long long fnv_prime = 1099511628211ULL;

void hash_bytes(unsigned long long& value, const void* data, const std::size_t size)
{
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0; index < size; ++index)
    {
        value ^= static_cast<unsigned long long>(bytes[index]);
        value *= fnv_prime;
    }
}

std::string join_path(const std::string& directory, const std::string& name)
{
    if (directory.empty()) return name;
    const char last = directory[directory.size() - 1];
    if (last == '/' || last == '\\') return directory + name;
    return directory + "/" + name;
}

std::string link_cache_metadata_path(const std::string& cache_directory)
{
    return join_path(cache_directory, "links.meta");
}

std::string link_cache_data_path(const std::string& cache_directory)
{
    return join_path(cache_directory, "links.bin");
}

bool parse_header_lines(const std::string& text, const std::string& magic,
                        std::map<std::string, std::string>& values,
                        std::string& error)
{
    std::istringstream stream(text);
    std::string line;
    if (!std::getline(stream, line))
    {
        error = "cache header is empty";
        return false;
    }
    if (!line.empty() && line[line.size() - 1] == '\r')
    {
        line.erase(line.size() - 1);
    }
    if (line != magic)
    {
        error = "cache header magic does not match";
        return false;
    }
    bool saw_end = false;
    while (std::getline(stream, line))
    {
        if (!line.empty() && line[line.size() - 1] == '\r')
        {
            line.erase(line.size() - 1);
        }
        if (line == header_end)
        {
            saw_end = true;
            break;
        }
        if (line.empty()) continue;
        const std::size_t separator = line.find_first_of(" \t");
        const std::string key = line.substr(0, separator);
        std::string value;
        if (separator != std::string::npos)
        {
            const std::size_t value_start = line.find_first_not_of(" \t", separator);
            if (value_start != std::string::npos)
            {
                value = line.substr(value_start);
            }
        }
        if (key.empty())
        {
            error = "cache header contains an empty key";
            return false;
        }
        if (values.find(key) != values.end())
        {
            error = "cache header contains duplicate key " + key;
            return false;
        }
        values[key] = value;
    }
    if (!saw_end)
    {
        error = "cache header is missing end_header";
        return false;
    }
    return true;
}

template <typename T>
bool parse_scalar(const std::map<std::string, std::string>& values,
                  const std::string& key, T& value, std::string& error)
{
    const std::map<std::string, std::string>::const_iterator iterator
        = values.find(key);
    if (iterator == values.end())
    {
        error = "cache header is missing key " + key;
        return false;
    }
    std::istringstream parser(iterator->second);
    T parsed;
    std::string trailing;
    if (!(parser >> parsed) || (parser >> trailing))
    {
        error = "cache header has invalid value for " + key;
        return false;
    }
    value = parsed;
    return true;
}

bool parse_string_value(const std::map<std::string, std::string>& values,
                        const std::string& key, std::string& value,
                        std::string& error)
{
    const std::map<std::string, std::string>::const_iterator iterator
        = values.find(key);
    if (iterator == values.end())
    {
        error = "cache header is missing key " + key;
        return false;
    }
    value = iterator->second;
    return true;
}

template <typename T>
bool require_equal(const char* name, const T& cached, const T& expected,
                   std::string& error)
{
    if (cached == expected) return true;
    error = std::string("cache metadata mismatch: ") + name;
    return false;
}

std::string make_temporary_path(const std::string& path)
{
    static std::atomic<unsigned long long> sequence(0);
    const unsigned long long counter
        = sequence.fetch_add(1, std::memory_order_relaxed);
    const long long timestamp
        = std::chrono::high_resolution_clock::now().time_since_epoch().count();
#ifdef _WIN32
    const long process_id = static_cast<long>(_getpid());
#else
    const long process_id = static_cast<long>(getpid());
#endif
    std::ostringstream suffix;
    suffix << ".tmp." << process_id << "." << timestamp << "." << counter;
    return path + suffix.str();
}

bool write_text_file_atomic(const std::string& path, const std::string& text,
                            std::string& error)
{
    const std::string temporary_path = make_temporary_path(path);
    {
        std::ofstream output(temporary_path.c_str(), std::ios::binary);
        if (!output)
        {
            error = "cannot open cache metadata for writing: " + temporary_path;
            return false;
        }
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        output.close();
        if (!output)
        {
            std::remove(temporary_path.c_str());
            error = "failed to write cache metadata: " + temporary_path;
            return false;
        }
    }
    if (std::rename(temporary_path.c_str(), path.c_str()) != 0)
    {
        std::remove(temporary_path.c_str());
        error = "cannot replace cache metadata: " + path;
        return false;
    }
    return true;
}

bool read_text_file(const std::string& path, std::string& text, std::string& error)
{
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input)
    {
        error = "cannot open cache metadata for reading: " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    if (!input.good() && !input.eof())
    {
        error = "failed to read cache metadata: " + path;
        return false;
    }
    text = buffer.str();
    return true;
}

// Both readers inspect the same bounded prefix of the open data file.
const int data_header_limit = 4096;

bool parse_data_header_prefix(const std::string& prefix,
                              const FiniteFieldLinkDataHeader& expected,
                              long long& header_bytes, std::string& error)
{
    std::istringstream input(prefix);
    std::string line;
    while (std::getline(input, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == header_end && !input.eof())
        {
            header_bytes = input.tellg();
            FiniteFieldLinkDataHeader parsed;
            return parse_finite_field_link_data_header(
                prefix.substr(0, header_bytes), expected, parsed, error);
        }
    }
    error = "cache data header is incomplete";
    return false;
}

bool validate_metadata_header(const FiniteFieldLinkCacheHeader& header,
                              std::string& error)
{
    if (header.direction < 1 || header.direction > 3
        || header.points_per_string < 2 || header.nks <= 0
        || header.basis_size <= 0 || header.global_rows <= 0
        || header.global_columns <= 0 || header.nat < 0
        || header.rayleigh_lmax < 0 || header.mesh[0] <= 0
        || header.mesh[1] <= 0 || header.mesh[2] <= 0)
    {
        error = "cache metadata contains invalid values";
        return false;
    }
    return true;
}

bool validate_data_header(const FiniteFieldLinkDataHeader& header,
                          std::string& error)
{
    if (header.direction < 1 || header.direction > 3
        || header.matrix_count <= 0 || header.global_rows <= 0
        || header.global_columns <= 0)
    {
        error = "cache data header contains invalid values";
        return false;
    }
    return true;
}

bool validate_index_list(const std::vector<int>& indices, const int global_size,
                         const char* name, std::string& error)
{
    std::vector<unsigned char> seen(static_cast<std::size_t>(global_size), 0);
    for (std::size_t index = 0; index < indices.size(); ++index)
    {
        const int global_index = indices[index];
        if (global_index < 0 || global_index >= global_size)
        {
            error = std::string("cache layout ") + name
                    + " index is out of range";
            return false;
        }
        if (seen[static_cast<std::size_t>(global_index)] != 0)
        {
            error = std::string("cache layout ") + name
                    + " index is duplicated";
            return false;
        }
        seen[static_cast<std::size_t>(global_index)] = 1;
    }
    return true;
}

bool validate_layout(const FiniteFieldLinkLayout& layout,
                     const int global_rows, const int global_columns,
                     const bool require_full, std::string& error)
{
    if (layout.global_rows != global_rows
        || layout.global_columns != global_columns)
    {
        error = "cache layout global dimensions do not match";
        return false;
    }
    if (!validate_index_list(layout.local_rows, global_rows, "row", error)
        || !validate_index_list(layout.local_cols, global_columns, "column",
                                error))
    {
        return false;
    }
    if (require_full
        && (static_cast<int>(layout.local_rows.size()) != global_rows
            || static_cast<int>(layout.local_cols.size()) != global_columns))
    {
        error = "cache layout does not cover the full matrix";
        return false;
    }
    return true;
}

bool is_identity_layout(const FiniteFieldLinkLayout& layout)
{
    if (static_cast<int>(layout.local_rows.size()) != layout.global_rows
        || static_cast<int>(layout.local_cols.size()) != layout.global_columns)
    {
        return false;
    }
    for (int row = 0; row < layout.global_rows; ++row)
    {
        if (layout.local_rows[static_cast<std::size_t>(row)] != row) return false;
    }
    for (int column = 0; column < layout.global_columns; ++column)
    {
        if (layout.local_cols[static_cast<std::size_t>(column)] != column)
        {
            return false;
        }
    }
    return true;
}

FiniteFieldLinkDataHeader make_data_header(
    const FiniteFieldLinkCacheHeader& metadata)
{
    FiniteFieldLinkDataHeader header;
    header.direction = metadata.direction;
    header.matrix_count = metadata.nks;
    header.global_rows = metadata.global_rows;
    header.global_columns = metadata.global_columns;
    header.key_hash = finite_field_link_metadata_key_hash(metadata);
    return header;
}

#ifdef __MPI

void broadcast_string(MPI_Comm communicator, std::string& value,
                      const int root)
{
    int rank = 0;
    MPI_Comm_rank(communicator, &rank);
    int size = 0;
    if (rank == root)
    {
        size = static_cast<int>(value.size());
    }
    MPI_Bcast(&size, 1, MPI_INT, root, communicator);
    if (rank != root)
    {
        value.resize(static_cast<std::size_t>(size));
    }
    if (size > 0)
    {
        MPI_Bcast(&value[0], size, MPI_CHAR, root, communicator);
    }
}

int make_row_type(const std::vector<int>& rows, MPI_Datatype& result)
{
    std::vector<int> starts;
    std::vector<int> lengths;
    for (int index : rows)
    {
        if (!starts.empty() && index == starts.back() + lengths.back())
        {
            ++lengths.back();
        }
        else
        {
            starts.push_back(index);
            lengths.push_back(1);
        }
    }
    return MPI_Type_indexed(starts.size(), lengths.data(), starts.data(),
                            MPI_DOUBLE_COMPLEX, &result);
}

bool build_mpi_matrix_filetype(const FiniteFieldLinkLayout& layout,
                               MPI_Datatype& filetype, std::string& error)
{
    int result;
    if (layout.local_rows.empty() || layout.local_cols.empty())
    {
        result = MPI_Type_contiguous(0, MPI_DOUBLE_COMPLEX, &filetype);
    }
    else
    {
        MPI_Datatype rows = MPI_DATATYPE_NULL;
        result = make_row_type(layout.local_rows, rows);
        if (result == MPI_SUCCESS)
        {
            // Use byte offsets for global columns. Intel MPI-IO misplaces them
            // when a nested indexed type uses a resized row type as its stride.
            const MPI_Aint stride = static_cast<MPI_Aint>(layout.global_rows) * sizeof(Complex);
            std::vector<MPI_Aint> offsets;
            offsets.reserve(layout.local_cols.size());
            for (int column : layout.local_cols)
            {
                offsets.push_back(column * stride);
            }
            result = MPI_Type_create_hindexed_block(offsets.size(), 1, offsets.data(), rows, &filetype);
            MPI_Type_free(&rows);
        }
    }
    if (result == MPI_SUCCESS)
    {
        result = MPI_Type_commit(&filetype);
        if (result != MPI_SUCCESS) MPI_Type_free(&filetype);
    }
    if (result == MPI_SUCCESS) return true;
    error = "cannot create MPI cache file type";
    return false;
}

bool make_collective_filetype(MPI_Comm communicator, const FiniteFieldLinkLayout& layout,
                              MPI_Datatype& filetype, std::string& error)
{
    const bool type_ok = build_mpi_matrix_filetype(layout, filetype, error);
    const int type_flag = type_ok ? 1 : 0;
    int all_type_ok = 0;
    MPI_Allreduce(&type_flag, &all_type_ok, 1, MPI_INT, MPI_MIN, communicator);
    if (all_type_ok == 0)
    {
        if (type_ok && filetype != MPI_DATATYPE_NULL)
        {
            MPI_Type_free(&filetype);
        }
        if (error.empty()) error = "cannot create MPI cache file type on another rank";
        return false;
    }
    return true;
}

bool read_mpi_data_header(MPI_File file, const FiniteFieldLinkDataHeader& expected,
                          long long& header_bytes, std::string& error)
{
    MPI_Offset size = 0;
    if (MPI_File_get_size(file, &size) != MPI_SUCCESS || size <= 0)
    {
        error = "cache data file is empty or unreadable";
        return false;
    }
    const int count = std::min<MPI_Offset>(size, data_header_limit);
    std::string prefix(count, '\0');
    if (MPI_File_read_at(file, 0, &prefix[0], count, MPI_BYTE, MPI_STATUS_IGNORE) != MPI_SUCCESS)
    {
        error = "failed to read cache data header";
        return false;
    }
    if (!parse_data_header_prefix(prefix, expected, header_bytes, error)) return false;
    const MPI_Offset elements = static_cast<MPI_Offset>(expected.global_rows) * expected.global_columns;
    if (size != header_bytes + elements * static_cast<MPI_Offset>(sizeof(Complex)) * expected.matrix_count)
    {
        error = "cache data file size does not match header";
        return false;
    }
    return true;
}

bool validate_layout_mpi(MPI_Comm communicator,
                         const FiniteFieldLinkLayout& layout,
                         const int global_rows, const int global_columns,
                         std::string& error)
{
    bool local_ok = validate_layout(layout, global_rows, global_columns, false, error);
    if (!layout.local_rows.empty() && layout.local_cols.size() > INT_MAX / layout.local_rows.size())
    {
        local_ok = false;
        error = "local matrix exceeds the MPI count limit";
    }
    const int local_flag = local_ok ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_flag, &all_ok, 1, MPI_INT, MPI_MIN, communicator);
    if (all_ok == 0)
    {
        if (error.empty())
        {
            error = "cache layout validation failed on another rank";
        }
        return false;
    }
    std::vector<int> local_row_counts(static_cast<std::size_t>(global_rows), 0);
    for (std::size_t index = 0; index < layout.local_rows.size(); ++index)
    {
        local_row_counts[static_cast<std::size_t>(layout.local_rows[index])] = 1;
    }
    std::vector<int> total_row_counts(static_cast<std::size_t>(global_rows), 0);
    MPI_Allreduce(local_row_counts.data(), total_row_counts.data(), global_rows,
                  MPI_INT, MPI_SUM, communicator);
    std::vector<int> local_column_counts(
        static_cast<std::size_t>(global_columns), 0);
    for (std::size_t index = 0; index < layout.local_cols.size(); ++index)
    {
        local_column_counts[static_cast<std::size_t>(layout.local_cols[index])]
            = 1;
    }
    std::vector<int> total_column_counts(
        static_cast<std::size_t>(global_columns), 0);
    MPI_Allreduce(local_column_counts.data(), total_column_counts.data(),
                  global_columns, MPI_INT, MPI_SUM, communicator);
    const int row_replication = total_row_counts[0];
    const int column_replication = total_column_counts[0];
    for (int row = 0; row < global_rows; ++row)
    {
        if (total_row_counts[static_cast<std::size_t>(row)] != row_replication)
        {
            error = "cache layout does not cover rows uniformly across ranks";
            return false;
        }
    }
    for (int column = 0; column < global_columns; ++column)
    {
        if (total_column_counts[static_cast<std::size_t>(column)]
            != column_replication)
        {
            error = "cache layout does not cover columns uniformly across ranks";
            return false;
        }
    }
    int communicator_size = 0;
    MPI_Comm_size(communicator, &communicator_size);
    if (row_replication <= 0 || column_replication <= 0
        || row_replication * column_replication != communicator_size)
    {
        error = "cache layout does not cover the full matrix across ranks";
        return false;
    }
    return true;
}

#endif

} // namespace

FiniteFieldStableHash::FiniteFieldStableHash() : value_(fnv_offset) {}

void FiniteFieldStableHash::add_int(const int value)
{
    hash_bytes(value_, &value, sizeof(value));
}

void FiniteFieldStableHash::add_double(const double value)
{
    hash_bytes(value_, &value, sizeof(value));
}

void FiniteFieldStableHash::add_string(const std::string& value)
{
    const int size = static_cast<int>(value.size());
    add_int(size);
    if (!value.empty())
    {
        hash_bytes(value_, value.data(), value.size());
    }
}

std::string FiniteFieldStableHash::hex() const
{
    std::ostringstream output;
    output << std::hex << std::setw(16) << std::setfill('0') << value_;
    return output.str();
}

std::string format_finite_field_link_metadata(
    const FiniteFieldLinkCacheHeader& header)
{
    std::ostringstream output;
    output << metadata_magic << "\n";
    output << "version " << cache_version << "\n";
    output << "direction " << header.direction << "\n";
    output << "mesh " << header.mesh[0] << " " << header.mesh[1] << " "
           << header.mesh[2] << "\n";
    output << "points_per_string " << header.points_per_string << "\n";
    output << "nks " << header.nks << "\n";
    output << "basis_size " << header.basis_size << "\n";
    output << "global_rows " << header.global_rows << "\n";
    output << "global_columns " << header.global_columns << "\n";
    output << "nat " << header.nat << "\n";
    output << "overlap_backend " << header.overlap_backend << "\n";
    output << "rayleigh_lmax " << header.rayleigh_lmax << "\n";
    output << "geometry_hash " << header.geometry_hash << "\n";
    output << "kpoints_hash " << header.kpoints_hash << "\n";
    output << "strings_hash " << header.strings_hash << "\n";
    output << header_end << "\n";
    return output.str();
}

bool parse_finite_field_link_metadata(
    const std::string& text, FiniteFieldLinkCacheHeader& header,
    std::string& error)
{
    std::map<std::string, std::string> values;
    if (!parse_header_lines(text, metadata_magic, values, error))
    {
        return false;
    }
    int version = 0;
    std::string mesh_text;
    if (!parse_scalar(values, "version", version, error)
        || !parse_scalar(values, "direction", header.direction, error)
        || !parse_string_value(values, "mesh", mesh_text, error)
        || !parse_scalar(values, "points_per_string", header.points_per_string, error)
        || !parse_scalar(values, "nks", header.nks, error)
        || !parse_scalar(values, "basis_size", header.basis_size, error)
        || !parse_scalar(values, "global_rows", header.global_rows, error)
        || !parse_scalar(values, "global_columns", header.global_columns, error)
        || !parse_scalar(values, "nat", header.nat, error)
        || !parse_string_value(values, "overlap_backend", header.overlap_backend, error)
        || !parse_scalar(values, "rayleigh_lmax", header.rayleigh_lmax, error)
        || !parse_string_value(values, "geometry_hash", header.geometry_hash, error)
        || !parse_string_value(values, "kpoints_hash", header.kpoints_hash, error)
        || !parse_string_value(values, "strings_hash", header.strings_hash, error))
    {
        return false;
    }
    if (version != cache_version)
    {
        error = "unsupported cache metadata version";
        return false;
    }
    std::istringstream mesh_parser(mesh_text);
    std::string trailing;
    if (!(mesh_parser >> header.mesh[0] >> header.mesh[1] >> header.mesh[2])
        || (mesh_parser >> trailing))
    {
        error = "cache metadata has invalid mesh";
        return false;
    }
    return validate_metadata_header(header, error);
}

bool finite_field_link_metadata_matches(
    const FiniteFieldLinkCacheHeader& cached,
    const FiniteFieldLinkCacheHeader& expected, std::string& error)
{
    if (!require_equal("direction", cached.direction, expected.direction, error)
        || !require_equal("mesh[0]", cached.mesh[0], expected.mesh[0], error)
        || !require_equal("mesh[1]", cached.mesh[1], expected.mesh[1], error)
        || !require_equal("mesh[2]", cached.mesh[2], expected.mesh[2], error)
        || !require_equal("points_per_string", cached.points_per_string,
                          expected.points_per_string, error)
        || !require_equal("nks", cached.nks, expected.nks, error)
        || !require_equal("basis_size", cached.basis_size, expected.basis_size, error)
        || !require_equal("global_rows", cached.global_rows,
                          expected.global_rows, error)
        || !require_equal("global_columns", cached.global_columns,
                          expected.global_columns, error)
        || !require_equal("nat", cached.nat, expected.nat, error)
        || !require_equal("overlap_backend", cached.overlap_backend,
                          expected.overlap_backend, error)
        || !require_equal("rayleigh_lmax", cached.rayleigh_lmax,
                          expected.rayleigh_lmax, error)
        || !require_equal("geometry_hash", cached.geometry_hash,
                          expected.geometry_hash, error)
        || !require_equal("kpoints_hash", cached.kpoints_hash,
                          expected.kpoints_hash, error)
        || !require_equal("strings_hash", cached.strings_hash,
                          expected.strings_hash, error))
    {
        return false;
    }
    return true;
}

std::string finite_field_link_metadata_key_hash(
    const FiniteFieldLinkCacheHeader& header)
{
    FiniteFieldStableHash hash;
    hash.add_int(header.direction);
    hash.add_int(header.mesh[0]);
    hash.add_int(header.mesh[1]);
    hash.add_int(header.mesh[2]);
    hash.add_int(header.points_per_string);
    hash.add_int(header.nks);
    hash.add_int(header.basis_size);
    hash.add_int(header.global_rows);
    hash.add_int(header.global_columns);
    hash.add_int(header.nat);
    hash.add_string(header.overlap_backend);
    hash.add_int(header.rayleigh_lmax);
    hash.add_string(header.geometry_hash);
    hash.add_string(header.kpoints_hash);
    hash.add_string(header.strings_hash);
    return hash.hex();
}

std::string format_finite_field_link_data_header(
    const FiniteFieldLinkDataHeader& header)
{
    std::ostringstream output;
    output << data_magic << "\n";
    output << "version " << cache_version << "\n";
    output << "direction " << header.direction << "\n";
    output << "matrix_count " << header.matrix_count << "\n";
    output << "global_rows " << header.global_rows << "\n";
    output << "global_columns " << header.global_columns << "\n";
    output << "key_hash " << header.key_hash << "\n";
    output << header_end << "\n";
    return output.str();
}

bool parse_finite_field_link_data_header(
    const std::string& text, const FiniteFieldLinkDataHeader& expected,
    FiniteFieldLinkDataHeader& header, std::string& error)
{
    std::map<std::string, std::string> values;
    if (!parse_header_lines(text, data_magic, values, error))
    {
        return false;
    }
    int version = 0;
    if (!parse_scalar(values, "version", version, error)
        || !parse_scalar(values, "direction", header.direction, error)
        || !parse_scalar(values, "matrix_count", header.matrix_count, error)
        || !parse_scalar(values, "global_rows", header.global_rows, error)
        || !parse_scalar(values, "global_columns", header.global_columns, error)
        || !parse_string_value(values, "key_hash", header.key_hash, error))
    {
        return false;
    }
    if (version != cache_version)
    {
        error = "unsupported cache data version";
        return false;
    }
    if (!validate_data_header(header, error))
    {
        return false;
    }
    return finite_field_link_data_header_matches(header, expected, error);
}

bool finite_field_link_data_header_matches(
    const FiniteFieldLinkDataHeader& cached,
    const FiniteFieldLinkDataHeader& expected, std::string& error)
{
    if (!require_equal("direction", cached.direction, expected.direction, error)
        || !require_equal("matrix_count", cached.matrix_count,
                          expected.matrix_count, error)
        || !require_equal("global_rows", cached.global_rows,
                          expected.global_rows, error)
        || !require_equal("global_columns", cached.global_columns,
                          expected.global_columns, error)
        || !require_equal("key_hash", cached.key_hash, expected.key_hash, error))
    {
        return false;
    }
    return true;
}

bool write_finite_field_link_metadata(
    const std::string& path, const FiniteFieldLinkCacheHeader& header,
    std::string& error)
{
    const std::string text = format_finite_field_link_metadata(header);
    return write_text_file_atomic(path, text, error);
}

bool read_finite_field_link_metadata(
    const std::string& path, FiniteFieldLinkCacheHeader& header,
    std::string& error)
{
    std::string text;
    if (!read_text_file(path, text, error))
    {
        return false;
    }
    return parse_finite_field_link_metadata(text, header, error);
}

bool write_finite_field_link_global_matrices(
    const std::string& path, const FiniteFieldLinkDataHeader& header,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<Complex>>& matrices,
    std::string& error)
{
    if (!validate_data_header(header, error))
    {
        return false;
    }
    if (static_cast<int>(matrices.size()) != header.matrix_count)
    {
        error = "cache link matrix count does not match header";
        return false;
    }
    if (!validate_layout(layout, header.global_rows, header.global_columns, true,
                         error))
    {
        return false;
    }
    const std::size_t local_rows = layout.local_rows.size();
    const std::size_t local_cols = layout.local_cols.size();
    const std::size_t local_size = local_rows * local_cols;
    for (std::size_t index = 0; index < matrices.size(); ++index)
    {
        if (matrices[index].size() != local_size)
        {
            error = "cache link matrix size does not match header";
            return false;
        }
    }

    const std::string header_text = format_finite_field_link_data_header(header);
    const std::string temporary_path = make_temporary_path(path);
    std::ofstream output(temporary_path.c_str(), std::ios::binary);
    if (!output)
    {
        error = "cannot open cache data for writing: " + temporary_path;
        return false;
    }
    output.write(header_text.data(),
                 static_cast<std::streamsize>(header_text.size()));
    const bool identity = is_identity_layout(layout);
    const std::size_t global_size
        = static_cast<std::size_t>(header.global_rows) * header.global_columns;
    std::vector<Complex> global;
    for (int matrix_index = 0;
         matrix_index < header.matrix_count && output; ++matrix_index)
    {
        if (identity)
        {
            const std::vector<Complex>& matrix = matrices[matrix_index];
            if (!matrix.empty())
            {
                output.write(reinterpret_cast<const char*>(matrix.data()),
                             static_cast<std::streamsize>(
                                 matrix.size() * sizeof(Complex)));
            }
        }
        else
        {
            global.assign(global_size, Complex(0.0, 0.0));
            const std::vector<Complex>& matrix = matrices[matrix_index];
            for (std::size_t local_col = 0; local_col < local_cols; ++local_col)
            {
                const int global_col = layout.local_cols[local_col];
                for (std::size_t local_row = 0; local_row < local_rows;
                     ++local_row)
                {
                    const int global_row = layout.local_rows[local_row];
                    global[static_cast<std::size_t>(global_col)
                               * static_cast<std::size_t>(header.global_rows)
                           + static_cast<std::size_t>(global_row)]
                        = matrix[local_col * local_rows + local_row];
                }
            }
            output.write(reinterpret_cast<const char*>(global.data()),
                         static_cast<std::streamsize>(
                             global.size() * sizeof(Complex)));
        }
    }
    output.close();
    if (!output)
    {
        std::remove(temporary_path.c_str());
        error = "failed to write cache data: " + temporary_path;
        return false;
    }
    if (std::rename(temporary_path.c_str(), path.c_str()) != 0)
    {
        std::remove(temporary_path.c_str());
        error = "cannot replace cache data: " + path;
        return false;
    }
    return true;
}

bool read_finite_field_link_global_matrices(
    const std::string& path, const FiniteFieldLinkDataHeader& expected,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<Complex>>& matrices, std::string& error)
{
    if (!validate_data_header(expected, error))
    {
        return false;
    }
    if (!validate_layout(layout, expected.global_rows, expected.global_columns,
                         false, error))
    {
        return false;
    }
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input)
    {
        error = "cannot open cache data for reading: " + path;
        return false;
    }
    std::string prefix(data_header_limit, '\0');
    input.read(&prefix[0], prefix.size());
    prefix.resize(input.gcount());
    long long header_bytes = 0;
    if (!parse_data_header_prefix(prefix, expected, header_bytes, error)) return false;
    input.clear();
    input.seekg(0, std::ios::end);
    const std::streamoff file_size = input.tellg();
    const long long matrix_elements
        = static_cast<long long>(expected.global_rows) * expected.global_columns;
    const long long expected_size
        = header_bytes
          + matrix_elements * static_cast<long long>(sizeof(Complex))
                * expected.matrix_count;
    if (file_size < 0 || static_cast<long long>(file_size) != expected_size)
    {
        error = "cache data file size does not match header";
        return false;
    }
    input.seekg(static_cast<std::streamoff>(header_bytes), std::ios::beg);
    if (!input)
    {
        error = "cannot seek cache data: " + path;
        return false;
    }

    const std::size_t local_rows = layout.local_rows.size();
    const std::size_t local_cols = layout.local_cols.size();
    const std::size_t local_size = local_rows * local_cols;
    const std::size_t global_size = static_cast<std::size_t>(matrix_elements);
    const bool identity = is_identity_layout(layout);
    matrices.assign(expected.matrix_count, std::vector<Complex>());
    std::vector<Complex> global;
    for (int matrix_index = 0; matrix_index < expected.matrix_count;
         ++matrix_index)
    {
        if (identity)
        {
            matrices[matrix_index].assign(local_size, Complex(0.0, 0.0));
            if (local_size > 0)
            {
                const std::size_t bytes = local_size * sizeof(Complex);
                input.read(reinterpret_cast<char*>(matrices[matrix_index].data()),
                           static_cast<std::streamsize>(bytes));
                if (!input
                    || static_cast<std::size_t>(input.gcount()) != bytes)
                {
                    error = "cache data payload is truncated";
                    return false;
                }
            }
        }
        else
        {
            global.assign(global_size, Complex(0.0, 0.0));
            if (global_size > 0)
            {
                const std::size_t bytes = global_size * sizeof(Complex);
                input.read(reinterpret_cast<char*>(global.data()),
                           static_cast<std::streamsize>(bytes));
                if (!input
                    || static_cast<std::size_t>(input.gcount()) != bytes)
                {
                    error = "cache data payload is truncated";
                    return false;
                }
            }
            matrices[matrix_index].assign(local_size, Complex(0.0, 0.0));
            for (std::size_t local_col = 0; local_col < local_cols; ++local_col)
            {
                const int global_col = layout.local_cols[local_col];
                for (std::size_t local_row = 0; local_row < local_rows;
                     ++local_row)
                {
                    const int global_row = layout.local_rows[local_row];
                    matrices[matrix_index][local_col * local_rows + local_row]
                        = global[static_cast<std::size_t>(global_col)
                                     * static_cast<std::size_t>(expected.global_rows)
                                 + static_cast<std::size_t>(global_row)];
                }
            }
        }
    }
    return true;
}

bool load_finite_field_link_cache_serial(
    const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& expected_metadata,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<Complex>>& matrices, std::string& error)
{
    FiniteFieldLinkCacheHeader cached_metadata;
    if (!read_finite_field_link_metadata(
            link_cache_metadata_path(cache_directory), cached_metadata, error))
    {
        return false;
    }
    if (!finite_field_link_metadata_matches(cached_metadata, expected_metadata,
                                            error))
    {
        return false;
    }
    const FiniteFieldLinkDataHeader expected_data
        = make_data_header(expected_metadata);
    return read_finite_field_link_global_matrices(
        link_cache_data_path(cache_directory), expected_data, layout, matrices,
        error);
}

bool store_finite_field_link_cache_serial(
    const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& metadata,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<Complex>>& matrices, std::string& error)
{
    if (!validate_metadata_header(metadata, error))
    {
        return false;
    }
    if (!ensure_finite_field_cache_directory(cache_directory, error))
    {
        return false;
    }
    const FiniteFieldLinkDataHeader data_header = make_data_header(metadata);
    if (!write_finite_field_link_global_matrices(
            link_cache_data_path(cache_directory), data_header, layout, matrices,
            error))
    {
        return false;
    }
    return write_finite_field_link_metadata(link_cache_metadata_path(cache_directory),
                                            metadata, error);
}

#ifdef __MPI

bool store_finite_field_link_cache_mpi(
    MPI_Comm communicator, const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& metadata,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<Complex>>& matrices, std::string& error)
{
    int rank = 0;
    MPI_Comm_rank(communicator, &rank);

    bool local_ok = validate_metadata_header(metadata, error);
    const std::size_t local_size = layout.local_rows.size() * layout.local_cols.size();
    if (local_ok)
    {
        if (static_cast<int>(matrices.size()) != metadata.nks)
        {
            error = "cache link matrix count does not match header";
            local_ok = false;
        }
        else
        {
            for (std::size_t index = 0; index < matrices.size(); ++index)
            {
                if (matrices[index].size() != local_size)
                {
                    error = "cache link matrix size does not match header";
                    local_ok = false;
                    break;
                }
            }
        }
    }
    const int local_flag = local_ok ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&local_flag, &all_ok, 1, MPI_INT, MPI_MIN, communicator);
    if (all_ok == 0)
    {
        if (error.empty()) error = "link cache validation failed on another rank";
        return false;
    }
    if (!validate_layout_mpi(communicator, layout, metadata.global_rows,
                             metadata.global_columns, error))
    {
        return false;
    }

    int directory_ok = 1;
    if (rank == 0) directory_ok = ensure_finite_field_cache_directory(cache_directory, error);
    MPI_Bcast(&directory_ok, 1, MPI_INT, 0, communicator);
    if (!directory_ok)
    {
        broadcast_string(communicator, error, 0);
        return false;
    }

    MPI_Datatype filetype = MPI_DATATYPE_NULL;
    if (!make_collective_filetype(communicator, layout, filetype, error)) return false;

    const std::string data_path = link_cache_data_path(cache_directory);
    const std::string metadata_path = link_cache_metadata_path(cache_directory);
    std::string temporary_path;
    if (rank == 0)
    {
        temporary_path = make_temporary_path(data_path);
    }
    broadcast_string(communicator, temporary_path, 0);

    MPI_File file = MPI_FILE_NULL;
    const int open_result = MPI_File_open(
        communicator, temporary_path.c_str(),
        MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file);
    if (open_result != MPI_SUCCESS)
    {
        MPI_Type_free(&filetype);
        error = "cannot open cache data for writing: " + temporary_path;
        return false;
    }
    MPI_File_set_errhandler(file, MPI_ERRORS_RETURN);

    std::string header_text;
    long long header_bytes = 0;
    if (rank == 0)
    {
        const FiniteFieldLinkDataHeader data_header = make_data_header(metadata);
        header_text = format_finite_field_link_data_header(data_header);
        header_bytes = header_text.size();
    }
    MPI_Bcast(&header_bytes, 1, MPI_LONG_LONG, 0, communicator);
    const long long matrix_bytes
        = static_cast<long long>(metadata.global_rows)
          * metadata.global_columns * static_cast<long long>(sizeof(Complex));
    const long long total_bytes
        = header_bytes + matrix_bytes * metadata.nks;

    int local_io_fail = 0;
    int result = MPI_File_set_size(file, 0);
    if (result != MPI_SUCCESS) local_io_fail = 1;
    if (rank == 0)
    {
        result = MPI_File_write_at(file, 0, header_text.data(),
                                   static_cast<int>(header_text.size()),
                                   MPI_BYTE, MPI_STATUS_IGNORE);
        if (result != MPI_SUCCESS) local_io_fail = 1;
    }
    MPI_Barrier(communicator);

    const Complex dummy(0.0, 0.0);
    for (int matrix_index = 0; matrix_index < metadata.nks; ++matrix_index)
    {
        const MPI_Offset displacement
            = static_cast<MPI_Offset>(header_bytes)
              + static_cast<MPI_Offset>(matrix_index)
                    * static_cast<MPI_Offset>(matrix_bytes);
        result = MPI_File_set_view(file, displacement, MPI_DOUBLE_COMPLEX,
                                   filetype, "native", MPI_INFO_NULL);
        if (result != MPI_SUCCESS) local_io_fail = 1;
        const Complex* buffer
            = local_size > 0 ? matrices[matrix_index].data() : &dummy;
        result = MPI_File_write_all(file, buffer,
                                    static_cast<int>(local_size),
                                    MPI_DOUBLE_COMPLEX, MPI_STATUS_IGNORE);
        if (result != MPI_SUCCESS) local_io_fail = 1;
    }
    MPI_Barrier(communicator);
    MPI_Offset actual_size = 0;
    result = MPI_File_get_size(file, &actual_size);
    if (result != MPI_SUCCESS
        || actual_size != static_cast<MPI_Offset>(total_bytes))
    {
        local_io_fail = 1;
    }
    result = MPI_File_sync(file);
    if (result != MPI_SUCCESS) local_io_fail = 1;
    result = MPI_File_close(&file);
    if (result != MPI_SUCCESS) local_io_fail = 1;
    MPI_Type_free(&filetype);

    int any_fail = 0;
    MPI_Allreduce(&local_io_fail, &any_fail, 1, MPI_INT, MPI_MAX, communicator);
    if (any_fail != 0)
    {
        if (rank == 0) std::remove(temporary_path.c_str());
        error = "failed to write cache data: " + temporary_path;
        return false;
    }

    bool success = true;
    if (rank == 0)
    {
        if (std::rename(temporary_path.c_str(), data_path.c_str()) != 0)
        {
            std::remove(temporary_path.c_str());
            error = "cannot replace cache data: " + data_path;
            success = false;
        }
        else if (!write_finite_field_link_metadata(metadata_path, metadata,
                                                   error))
        {
            success = false;
        }
    }
    int success_flag = success ? 1 : 0;
    MPI_Bcast(&success_flag, 1, MPI_INT, 0, communicator);
    if (success_flag == 0)
    {
        broadcast_string(communicator, error, 0);
        return false;
    }
    return true;
}

bool load_finite_field_link_cache_mpi(
    MPI_Comm communicator, const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& expected_metadata,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<Complex>>& matrices, std::string& error)
{
    int rank = 0;
    MPI_Comm_rank(communicator, &rank);
    const std::string metadata_path = link_cache_metadata_path(cache_directory);
    const std::string data_path = link_cache_data_path(cache_directory);

    int ready = 1;
    if (rank == 0)
    {
        FiniteFieldLinkCacheHeader cached;
        ready = read_finite_field_link_metadata(metadata_path, cached, error)
                && finite_field_link_metadata_matches(cached, expected_metadata, error);
    }
    MPI_Bcast(&ready, 1, MPI_INT, 0, communicator);
    if (!ready)
    {
        broadcast_string(communicator, error, 0);
        return false;
    }

    if (!validate_layout_mpi(communicator, layout, expected_metadata.global_rows,
                             expected_metadata.global_columns, error))
    {
        return false;
    }

    MPI_Datatype filetype = MPI_DATATYPE_NULL;
    if (!make_collective_filetype(communicator, layout, filetype, error)) return false;

    MPI_File file = MPI_FILE_NULL;
    const int open_result = MPI_File_open(communicator, data_path.c_str(),
                                          MPI_MODE_RDONLY, MPI_INFO_NULL,
                                          &file);
    if (open_result != MPI_SUCCESS)
    {
        MPI_Type_free(&filetype);
        error = "cannot open cache data for reading: " + data_path;
        return false;
    }
    MPI_File_set_errhandler(file, MPI_ERRORS_RETURN);

    long long header_bytes = 0;
    int header_ok = 1;
    if (rank == 0)
    {
        const FiniteFieldLinkDataHeader expected = make_data_header(expected_metadata);
        header_ok = read_mpi_data_header(file, expected, header_bytes, error);
    }
    MPI_Bcast(&header_ok, 1, MPI_INT, 0, communicator);
    if (!header_ok)
    {
        broadcast_string(communicator, error, 0);
        MPI_File_close(&file);
        MPI_Type_free(&filetype);
        return false;
    }
    MPI_Bcast(&header_bytes, 1, MPI_LONG_LONG, 0, communicator);

    const std::size_t local_size = layout.local_rows.size() * layout.local_cols.size();
    matrices.assign(expected_metadata.nks, std::vector<Complex>());
    for (int matrix_index = 0; matrix_index < expected_metadata.nks;
         ++matrix_index)
    {
        matrices[matrix_index].assign(local_size, Complex(0.0, 0.0));
    }
    const long long matrix_bytes
        = static_cast<long long>(expected_metadata.global_rows)
          * expected_metadata.global_columns
          * static_cast<long long>(sizeof(Complex));
    Complex dummy(0.0, 0.0);
    int local_io_fail = 0;
    for (int matrix_index = 0; matrix_index < expected_metadata.nks;
         ++matrix_index)
    {
        const MPI_Offset displacement
            = static_cast<MPI_Offset>(header_bytes)
              + static_cast<MPI_Offset>(matrix_index)
                    * static_cast<MPI_Offset>(matrix_bytes);
        int result = MPI_File_set_view(file, displacement, MPI_DOUBLE_COMPLEX,
                                       filetype, "native", MPI_INFO_NULL);
        if (result != MPI_SUCCESS) local_io_fail = 1;
        Complex* buffer
            = local_size > 0 ? matrices[matrix_index].data() : &dummy;
        result = MPI_File_read_all(file, buffer,
                                   static_cast<int>(local_size),
                                   MPI_DOUBLE_COMPLEX, MPI_STATUS_IGNORE);
        if (result != MPI_SUCCESS) local_io_fail = 1;
    }
    int close_result = MPI_File_close(&file);
    if (close_result != MPI_SUCCESS) local_io_fail = 1;
    MPI_Type_free(&filetype);
    int any_fail = 0;
    MPI_Allreduce(&local_io_fail, &any_fail, 1, MPI_INT, MPI_MAX, communicator);
    if (any_fail != 0)
    {
        error = "failed to read cache data: " + data_path;
        return false;
    }
    return true;
}

#endif

bool ensure_finite_field_cache_directory(
    const std::string& directory, std::string& error)
{
    if (directory.empty())
    {
        error = "cache directory path is empty";
        return false;
    }
    std::string current;
    std::size_t position = 0;
    if (directory[0] == '/')
    {
        current = "/";
        position = 1;
    }
    while (position <= directory.size())
    {
        const std::size_t slash = directory.find('/', position);
        const std::size_t length = slash == std::string::npos
                                       ? std::string::npos
                                       : slash - position;
        const std::string component = directory.substr(position, length);
        if (!component.empty() && component != ".")
        {
            if (!current.empty() && current[current.size() - 1] != '/')
            {
                current += "/";
            }
            current += component;
            if (ModuleBase::make_directory(current) != 0 && errno != EEXIST)
            {
                error = "cannot create cache directory: " + current;
                return false;
            }
        }
        if (slash == std::string::npos) break;
        position = slash + 1;
    }
    return true;
}

} // namespace hamilt
