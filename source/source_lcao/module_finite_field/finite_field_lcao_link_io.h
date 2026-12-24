#ifndef FINITE_FIELD_LCAO_LINK_IO_H
#define FINITE_FIELD_LCAO_LINK_IO_H

#include <complex>
#include <string>
#include <vector>

#ifdef __MPI
#include <mpi.h>
#endif

namespace hamilt
{

struct FiniteFieldLinkCacheHeader
{
    int direction = 0;
    int mesh[3] = {0, 0, 0};
    int points_per_string = 0;
    int nks = 0;
    int basis_size = 0;
    int global_rows = 0;
    int global_columns = 0;
    int nat = 0;
    std::string overlap_backend;
    int rayleigh_lmax = 0;
    std::string geometry_hash;
    std::string kpoints_hash;
    std::string strings_hash;
};

struct FiniteFieldLinkDataHeader
{
    int direction = 0;
    int matrix_count = 0;
    int global_rows = 0;
    int global_columns = 0;
    std::string key_hash;
};

struct FiniteFieldLinkLayout
{
    int global_rows = 0;
    int global_columns = 0;
    // Global row/column index owned by the local process.  Matrix entries are
    // stored column-major with local_rows.size() as the leading dimension.
    std::vector<int> local_rows;
    std::vector<int> local_cols;
};

class FiniteFieldStableHash
{
  public:
    FiniteFieldStableHash();
    void add_int(const int value);
    void add_double(const double value);
    void add_string(const std::string& value);
    std::string hex() const;

  private:
    unsigned long long value_;
};

std::string format_finite_field_link_metadata(
    const FiniteFieldLinkCacheHeader& header);
bool parse_finite_field_link_metadata(
    const std::string& text, FiniteFieldLinkCacheHeader& header,
    std::string& error);
bool finite_field_link_metadata_matches(
    const FiniteFieldLinkCacheHeader& cached,
    const FiniteFieldLinkCacheHeader& expected, std::string& error);
std::string finite_field_link_metadata_key_hash(
    const FiniteFieldLinkCacheHeader& header);

std::string format_finite_field_link_data_header(
    const FiniteFieldLinkDataHeader& header);
bool parse_finite_field_link_data_header(
    const std::string& text, const FiniteFieldLinkDataHeader& expected,
    FiniteFieldLinkDataHeader& header, std::string& error);
bool finite_field_link_data_header_matches(
    const FiniteFieldLinkDataHeader& cached,
    const FiniteFieldLinkDataHeader& expected, std::string& error);

bool write_finite_field_link_metadata(
    const std::string& path, const FiniteFieldLinkCacheHeader& header,
    std::string& error);
bool read_finite_field_link_metadata(
    const std::string& path, FiniteFieldLinkCacheHeader& header,
    std::string& error);

bool write_finite_field_link_global_matrices(
    const std::string& path, const FiniteFieldLinkDataHeader& header,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);
bool read_finite_field_link_global_matrices(
    const std::string& path, const FiniteFieldLinkDataHeader& expected,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);

bool load_finite_field_link_cache_serial(
    const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& expected_metadata,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);
bool store_finite_field_link_cache_serial(
    const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& metadata,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);

#ifdef __MPI
bool load_finite_field_link_cache_mpi(
    MPI_Comm communicator, const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& expected_metadata,
    const FiniteFieldLinkLayout& layout,
    std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);
bool store_finite_field_link_cache_mpi(
    MPI_Comm communicator, const std::string& cache_directory,
    const FiniteFieldLinkCacheHeader& metadata,
    const FiniteFieldLinkLayout& layout,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);
#endif

bool ensure_finite_field_cache_directory(
    const std::string& directory, std::string& error);

} // namespace hamilt

#endif
