#include "finite_field_lcao_link_io.h"

#include "source_base/fs_compat.h"

#include <atomic>
#include <cerrno>
#include <chrono>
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

const char* const metadata_magic = "ABACUS_FINITE_FIELD_LCAO_LINK_CACHE";
const char* const rank_magic = "ABACUS_FINITE_FIELD_LCAO_LINK_RANK";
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

bool write_rank_header_and_payload(
    const std::string& path, const std::string& header_text,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    const std::vector<FiniteFieldDerivativeEntry>& entries,
    const bool gradients, std::string& error)
{
    const std::string temporary_path = make_temporary_path(path);
    {
        std::ofstream output(temporary_path.c_str(), std::ios::binary);
        if (!output)
        {
            error = "cannot open cache data for writing: " + temporary_path;
            return false;
        }
        output.write(header_text.data(), static_cast<std::streamsize>(header_text.size()));
        if (gradients)
        {
            for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index)
            {
                const int index = entries[entry_index].index;
                output.write(reinterpret_cast<const char*>(&index),
                             static_cast<std::streamsize>(sizeof(index)));
                for (std::size_t matrix_index = 0;
                     matrix_index < entries[entry_index].matrices.size(); ++matrix_index)
                {
                    const std::vector<std::complex<double>>& matrix
                        = entries[entry_index].matrices[matrix_index];
                    if (!matrix.empty())
                    {
                        output.write(
                            reinterpret_cast<const char*>(matrix.data()),
                            static_cast<std::streamsize>(
                                matrix.size() * sizeof(std::complex<double>)));
                    }
                }
            }
        }
        else
        {
            for (std::size_t matrix_index = 0; matrix_index < matrices.size();
                 ++matrix_index)
            {
                if (!matrices[matrix_index].empty())
                {
                    output.write(
                        reinterpret_cast<const char*>(matrices[matrix_index].data()),
                        static_cast<std::streamsize>(
                            matrices[matrix_index].size()
                            * sizeof(std::complex<double>)));
                }
            }
        }
        output.close();
        if (!output)
        {
            std::remove(temporary_path.c_str());
            error = "failed to write cache data: " + temporary_path;
            return false;
        }
    }
    if (std::rename(temporary_path.c_str(), path.c_str()) != 0)
    {
        std::remove(temporary_path.c_str());
        error = "cannot replace cache data: " + path;
        return false;
    }
    return true;
}

bool read_rank_header(std::istream& input, const std::string& path,
                      const FiniteFieldLinkRankHeader& expected,
                      FiniteFieldLinkRankHeader& header, std::string& error)
{
    std::string header_text;
    std::string line;
    bool saw_end = false;
    while (std::getline(input, line))
    {
        if (!line.empty() && line[line.size() - 1] == '\r')
        {
            line.erase(line.size() - 1);
        }
        header_text += line;
        header_text += "\n";
        if (line == header_end)
        {
            saw_end = true;
            break;
        }
    }
    if (!saw_end)
    {
        error = "cache data header is incomplete: " + path;
        return false;
    }
    return parse_finite_field_link_rank_header(header_text, expected, header, error);
}

bool read_complex_matrix(std::istream& input, std::vector<std::complex<double>>& matrix,
                         const std::size_t count, std::string& error)
{
    matrix.assign(count, std::complex<double>(0.0, 0.0));
    if (count == 0) return true;
    const std::size_t bytes = count * sizeof(std::complex<double>);
    input.read(reinterpret_cast<char*>(matrix.data()),
               static_cast<std::streamsize>(bytes));
    if (!input || static_cast<std::size_t>(input.gcount()) != bytes)
    {
        error = "cache data payload is truncated";
        return false;
    }
    return true;
}

} // namespace

FiniteFieldStableHash::FiniteFieldStableHash() : value_(fnv_offset) {}

void FiniteFieldStableHash::add_int(const int value)
{
    hash_bytes(value_, &value, sizeof(value));
}

void FiniteFieldStableHash::add_long_long(const long long value)
{
    hash_bytes(value_, &value, sizeof(value));
}

void FiniteFieldStableHash::add_bool(const bool value)
{
    const unsigned char byte = value ? 1 : 0;
    hash_bytes(value_, &byte, sizeof(byte));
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
    output << "kind " << header.kind << "\n";
    output << "direction " << header.direction << "\n";
    output << "mesh " << header.mesh[0] << " " << header.mesh[1] << " "
           << header.mesh[2] << "\n";
    output << "points_per_string " << header.points_per_string << "\n";
    output << "nks " << header.nks << "\n";
    output << "basis_size " << header.basis_size << "\n";
    output << "global_rows " << header.global_rows << "\n";
    output << "global_columns " << header.global_columns << "\n";
    output << "block_size " << header.block_size << "\n";
    output << "dim0 " << header.dim0 << "\n";
    output << "dim1 " << header.dim1 << "\n";
    output << "communicator_size " << header.communicator_size << "\n";
    output << "nat " << header.nat << "\n";
    output << "calculate_forces " << (header.calculate_forces ? 1 : 0) << "\n";
    output << "overlap_backend " << header.overlap_backend << "\n";
    output << "rayleigh_lmax " << header.rayleigh_lmax << "\n";
    output << "geometry_hash " << header.geometry_hash << "\n";
    output << "kpoints_hash " << header.kpoints_hash << "\n";
    output << "strings_hash " << header.strings_hash << "\n";
    output << "layout_hash " << header.layout_hash << "\n";
    output << header_end << "\n";
    return output.str();
}

bool parse_finite_field_link_metadata(
    const std::string& text, const std::string& expected_kind,
    FiniteFieldLinkCacheHeader& header, std::string& error)
{
    std::map<std::string, std::string> values;
    if (!parse_header_lines(text, metadata_magic, values, error))
    {
        return false;
    }
    int version = 0;
    int calculate_forces = 0;
    std::string mesh_text;
    if (!parse_scalar(values, "version", version, error)
        || !parse_scalar(values, "kind", header.kind, error)
        || !parse_scalar(values, "direction", header.direction, error)
        || !parse_string_value(values, "mesh", mesh_text, error)
        || !parse_scalar(values, "points_per_string", header.points_per_string, error)
        || !parse_scalar(values, "nks", header.nks, error)
        || !parse_scalar(values, "basis_size", header.basis_size, error)
        || !parse_scalar(values, "global_rows", header.global_rows, error)
        || !parse_scalar(values, "global_columns", header.global_columns, error)
        || !parse_scalar(values, "block_size", header.block_size, error)
        || !parse_scalar(values, "dim0", header.dim0, error)
        || !parse_scalar(values, "dim1", header.dim1, error)
        || !parse_scalar(values, "communicator_size", header.communicator_size, error)
        || !parse_scalar(values, "nat", header.nat, error)
        || !parse_scalar(values, "calculate_forces", calculate_forces, error)
        || !parse_string_value(values, "overlap_backend", header.overlap_backend, error)
        || !parse_scalar(values, "rayleigh_lmax", header.rayleigh_lmax, error)
        || !parse_string_value(values, "geometry_hash", header.geometry_hash, error)
        || !parse_string_value(values, "kpoints_hash", header.kpoints_hash, error)
        || !parse_string_value(values, "strings_hash", header.strings_hash, error)
        || !parse_string_value(values, "layout_hash", header.layout_hash, error))
    {
        return false;
    }
    if (version != cache_version)
    {
        error = "unsupported cache metadata version";
        return false;
    }
    if (header.kind != expected_kind)
    {
        error = "cache metadata kind does not match";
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
    if (header.direction < 1 || header.direction > 3
        || header.points_per_string < 2 || header.nks <= 0
        || header.basis_size <= 0 || header.global_rows <= 0
        || header.global_columns <= 0 || header.block_size <= 0
        || header.dim0 <= 0 || header.dim1 <= 0
        || header.communicator_size <= 0 || header.nat < 0
        || (calculate_forces != 0 && calculate_forces != 1)
        || header.rayleigh_lmax < 0 || header.mesh[0] <= 0
        || header.mesh[1] <= 0 || header.mesh[2] <= 0)
    {
        error = "cache metadata contains invalid values";
        return false;
    }
    header.calculate_forces = calculate_forces != 0;
    return true;
}

bool finite_field_link_metadata_matches(
    const FiniteFieldLinkCacheHeader& cached,
    const FiniteFieldLinkCacheHeader& expected, std::string& error)
{
    if (!require_equal("kind", cached.kind, expected.kind, error)
        || !require_equal("direction", cached.direction, expected.direction, error)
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
        || !require_equal("block_size", cached.block_size, expected.block_size, error)
        || !require_equal("dim0", cached.dim0, expected.dim0, error)
        || !require_equal("dim1", cached.dim1, expected.dim1, error)
        || !require_equal("communicator_size", cached.communicator_size,
                          expected.communicator_size, error)
        || !require_equal("nat", cached.nat, expected.nat, error)
        || !require_equal("calculate_forces", cached.calculate_forces,
                          expected.calculate_forces, error)
        || !require_equal("overlap_backend", cached.overlap_backend,
                          expected.overlap_backend, error)
        || !require_equal("rayleigh_lmax", cached.rayleigh_lmax,
                          expected.rayleigh_lmax, error)
        || !require_equal("geometry_hash", cached.geometry_hash,
                          expected.geometry_hash, error)
        || !require_equal("kpoints_hash", cached.kpoints_hash,
                          expected.kpoints_hash, error)
        || !require_equal("strings_hash", cached.strings_hash,
                          expected.strings_hash, error)
        || !require_equal("layout_hash", cached.layout_hash,
                          expected.layout_hash, error))
    {
        return false;
    }
    return true;
}

std::string finite_field_link_metadata_key_hash(
    const FiniteFieldLinkCacheHeader& header)
{
    FiniteFieldStableHash hash;
    hash.add_string(header.kind);
    hash.add_int(header.direction);
    hash.add_int(header.mesh[0]);
    hash.add_int(header.mesh[1]);
    hash.add_int(header.mesh[2]);
    hash.add_int(header.points_per_string);
    hash.add_int(header.nks);
    hash.add_int(header.basis_size);
    hash.add_int(header.global_rows);
    hash.add_int(header.global_columns);
    hash.add_int(header.block_size);
    hash.add_int(header.dim0);
    hash.add_int(header.dim1);
    hash.add_int(header.communicator_size);
    hash.add_int(header.nat);
    hash.add_bool(header.calculate_forces);
    hash.add_string(header.overlap_backend);
    hash.add_int(header.rayleigh_lmax);
    hash.add_string(header.geometry_hash);
    hash.add_string(header.kpoints_hash);
    hash.add_string(header.strings_hash);
    hash.add_string(header.layout_hash);
    return hash.hex();
}

std::string format_finite_field_link_rank_header(
    const FiniteFieldLinkRankHeader& header)
{
    std::ostringstream output;
    output << rank_magic << "\n";
    output << "version " << cache_version << "\n";
    output << "kind " << header.kind << "\n";
    output << "direction " << header.direction << "\n";
    output << "rank_index " << header.rank_index << "\n";
    output << "matrix_count " << header.matrix_count << "\n";
    output << "local_size " << header.local_size << "\n";
    output << "row_size " << header.row_size << "\n";
    output << "col_size " << header.col_size << "\n";
    output << "global_rows " << header.global_rows << "\n";
    output << "global_columns " << header.global_columns << "\n";
    output << "entry_count " << header.entry_count << "\n";
    output << "local_layout_hash " << header.local_layout_hash << "\n";
    output << "key_hash " << header.key_hash << "\n";
    output << header_end << "\n";
    return output.str();
}

bool parse_finite_field_link_rank_header(
    const std::string& text, const FiniteFieldLinkRankHeader& expected,
    FiniteFieldLinkRankHeader& header, std::string& error)
{
    std::map<std::string, std::string> values;
    if (!parse_header_lines(text, rank_magic, values, error))
    {
        return false;
    }
    int version = 0;
    if (!parse_scalar(values, "version", version, error)
        || !parse_scalar(values, "kind", header.kind, error)
        || !parse_scalar(values, "direction", header.direction, error)
        || !parse_scalar(values, "rank_index", header.rank_index, error)
        || !parse_scalar(values, "matrix_count", header.matrix_count, error)
        || !parse_scalar(values, "local_size", header.local_size, error)
        || !parse_scalar(values, "row_size", header.row_size, error)
        || !parse_scalar(values, "col_size", header.col_size, error)
        || !parse_scalar(values, "global_rows", header.global_rows, error)
        || !parse_scalar(values, "global_columns", header.global_columns, error)
        || !parse_scalar(values, "entry_count", header.entry_count, error)
        || !parse_string_value(values, "local_layout_hash",
                               header.local_layout_hash, error)
        || !parse_string_value(values, "key_hash", header.key_hash, error))
    {
        return false;
    }
    if (version != cache_version)
    {
        error = "unsupported cache data version";
        return false;
    }
    if (header.matrix_count <= 0 || header.local_size < 0
        || header.row_size < 0 || header.col_size < 0
        || header.global_rows <= 0 || header.global_columns <= 0
        || header.entry_count < 0)
    {
        error = "cache data header contains invalid values";
        return false;
    }
    if (!require_equal("kind", header.kind, expected.kind, error)
        || !require_equal("direction", header.direction, expected.direction, error)
        || !require_equal("rank_index", header.rank_index, expected.rank_index, error)
        || !require_equal("matrix_count", header.matrix_count,
                          expected.matrix_count, error)
        || !require_equal("local_size", header.local_size,
                          expected.local_size, error)
        || !require_equal("row_size", header.row_size, expected.row_size, error)
        || !require_equal("col_size", header.col_size, expected.col_size, error)
        || !require_equal("global_rows", header.global_rows,
                          expected.global_rows, error)
        || !require_equal("global_columns", header.global_columns,
                          expected.global_columns, error)
        || !require_equal("entry_count", header.entry_count,
                          expected.entry_count, error)
        || !require_equal("local_layout_hash", header.local_layout_hash,
                          expected.local_layout_hash, error)
        || !require_equal("key_hash", header.key_hash, expected.key_hash, error))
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
    const std::string& path, const std::string& expected_kind,
    FiniteFieldLinkCacheHeader& header, std::string& error)
{
    std::string text;
    if (!read_text_file(path, text, error))
    {
        return false;
    }
    return parse_finite_field_link_metadata(text, expected_kind, header, error);
}

bool write_finite_field_link_matrices(
    const std::string& path, const FiniteFieldLinkRankHeader& header,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error)
{
    if (header.kind != "links"
        || static_cast<int>(matrices.size()) != header.matrix_count)
    {
        error = "cache link matrix count does not match header";
        return false;
    }
    for (std::size_t index = 0; index < matrices.size(); ++index)
    {
        if (matrices[index].size() != static_cast<std::size_t>(header.local_size))
        {
            error = "cache link matrix size does not match header";
            return false;
        }
    }
    const std::string header_text = format_finite_field_link_rank_header(header);
    std::vector<FiniteFieldDerivativeEntry> no_entries;
    return write_rank_header_and_payload(
        path, header_text, matrices, no_entries, false, error);
}

bool read_finite_field_link_matrices(
    const std::string& path, const FiniteFieldLinkRankHeader& expected,
    std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error)
{
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input)
    {
        error = "cannot open cache data for reading: " + path;
        return false;
    }
    FiniteFieldLinkRankHeader header;
    if (!read_rank_header(input, path, expected, header, error))
    {
        return false;
    }
    matrices.assign(header.matrix_count, std::vector<std::complex<double>>());
    const std::size_t matrix_size = static_cast<std::size_t>(header.local_size);
    for (int index = 0; index < header.matrix_count; ++index)
    {
        if (!read_complex_matrix(input, matrices[index], matrix_size, error))
        {
            return false;
        }
    }
    if (input.peek() != std::char_traits<char>::eof())
    {
        error = "cache data contains unexpected trailing bytes";
        return false;
    }
    return true;
}

bool write_finite_field_link_gradients(
    const std::string& path, const FiniteFieldLinkRankHeader& header,
    const std::vector<FiniteFieldDerivativeEntry>& entries, std::string& error)
{
    if (header.kind != "gradients"
        || static_cast<int>(entries.size()) != header.entry_count)
    {
        error = "cache gradient entry count does not match header";
        return false;
    }
    const std::size_t matrix_size = static_cast<std::size_t>(header.global_rows)
                                  * static_cast<std::size_t>(header.global_columns);
    int previous_index = -1;
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index)
    {
        if (entries[entry_index].index <= previous_index)
        {
            error = "cache gradient indices are not strictly increasing";
            return false;
        }
        previous_index = entries[entry_index].index;
        if (static_cast<int>(entries[entry_index].matrices.size())
            != header.matrix_count)
        {
            error = "cache gradient matrix count does not match header";
            return false;
        }
        for (std::size_t matrix_index = 0;
             matrix_index < entries[entry_index].matrices.size(); ++matrix_index)
        {
            if (entries[entry_index].matrices[matrix_index].size() != matrix_size)
            {
                error = "cache gradient matrix size does not match header";
                return false;
            }
        }
    }
    const std::string header_text = format_finite_field_link_rank_header(header);
    std::vector<std::vector<std::complex<double>>> no_matrices;
    return write_rank_header_and_payload(
        path, header_text, no_matrices, entries, true, error);
}

bool read_finite_field_link_gradients(
    const std::string& path, const FiniteFieldLinkRankHeader& expected,
    std::vector<FiniteFieldDerivativeEntry>& entries, std::string& error)
{
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input)
    {
        error = "cannot open cache data for reading: " + path;
        return false;
    }
    FiniteFieldLinkRankHeader header;
    if (!read_rank_header(input, path, expected, header, error))
    {
        return false;
    }
    entries.assign(header.entry_count, FiniteFieldDerivativeEntry());
    const std::size_t matrix_size = static_cast<std::size_t>(header.global_rows)
                                  * static_cast<std::size_t>(header.global_columns);
    int previous_index = -1;
    for (int entry_index = 0; entry_index < header.entry_count; ++entry_index)
    {
        int index = 0;
        input.read(reinterpret_cast<char*>(&index),
                   static_cast<std::streamsize>(sizeof(index)));
        if (!input || static_cast<std::size_t>(input.gcount()) != sizeof(index))
        {
            error = "cache gradient payload is truncated";
            return false;
        }
        if (index < 0 || index <= previous_index)
        {
            error = "cache gradient indices are invalid";
            return false;
        }
        previous_index = index;
        entries[entry_index].index = index;
        entries[entry_index].matrices.assign(
            header.matrix_count, std::vector<std::complex<double>>());
        for (int matrix_index = 0; matrix_index < header.matrix_count;
             ++matrix_index)
        {
            if (!read_complex_matrix(
                    input, entries[entry_index].matrices[matrix_index],
                    matrix_size, error))
            {
                return false;
            }
        }
    }
    if (input.peek() != std::char_traits<char>::eof())
    {
        error = "cache gradient data contains unexpected trailing bytes";
        return false;
    }
    return true;
}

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
