#ifndef FINITE_FIELD_LCAO_LINK_IO_H
#define FINITE_FIELD_LCAO_LINK_IO_H

#include <complex>
#include <string>
#include <vector>

namespace hamilt
{

struct FiniteFieldLinkCacheHeader
{
    std::string kind;
    int direction = 0;
    int mesh[3] = {0, 0, 0};
    int points_per_string = 0;
    int nks = 0;
    int basis_size = 0;
    int global_rows = 0;
    int global_columns = 0;
    int block_size = 0;
    int dim0 = 0;
    int dim1 = 0;
    int communicator_size = 0;
    int nat = 0;
    bool calculate_forces = false;
    std::string overlap_backend;
    int rayleigh_lmax = 0;
    std::string geometry_hash;
    std::string kpoints_hash;
    std::string strings_hash;
    std::string layout_hash;
};

struct FiniteFieldLinkRankHeader
{
    std::string kind;
    int direction = 0;
    int rank_index = 0;
    int matrix_count = 0;
    long long local_size = 0;
    int row_size = 0;
    int col_size = 0;
    int global_rows = 0;
    int global_columns = 0;
    int entry_count = 0;
    std::string local_layout_hash;
    std::string key_hash;
};

struct FiniteFieldDerivativeEntry
{
    int index = 0;
    std::vector<std::vector<std::complex<double>>> matrices;
};

class FiniteFieldStableHash
{
  public:
    FiniteFieldStableHash();
    void add_int(const int value);
    void add_long_long(const long long value);
    void add_bool(const bool value);
    void add_double(const double value);
    void add_string(const std::string& value);
    std::string hex() const;

  private:
    unsigned long long value_;
};

std::string format_finite_field_link_metadata(
    const FiniteFieldLinkCacheHeader& header);
bool parse_finite_field_link_metadata(
    const std::string& text, const std::string& expected_kind,
    FiniteFieldLinkCacheHeader& header, std::string& error);
bool finite_field_link_metadata_matches(
    const FiniteFieldLinkCacheHeader& cached,
    const FiniteFieldLinkCacheHeader& expected, std::string& error);
std::string finite_field_link_metadata_key_hash(
    const FiniteFieldLinkCacheHeader& header);

std::string format_finite_field_link_rank_header(
    const FiniteFieldLinkRankHeader& header);
bool parse_finite_field_link_rank_header(
    const std::string& text, const FiniteFieldLinkRankHeader& expected,
    FiniteFieldLinkRankHeader& header, std::string& error);

bool write_finite_field_link_metadata(
    const std::string& path, const FiniteFieldLinkCacheHeader& header,
    std::string& error);
bool read_finite_field_link_metadata(
    const std::string& path, const std::string& expected_kind,
    FiniteFieldLinkCacheHeader& header, std::string& error);

bool write_finite_field_link_matrices(
    const std::string& path, const FiniteFieldLinkRankHeader& header,
    const std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);
bool read_finite_field_link_matrices(
    const std::string& path, const FiniteFieldLinkRankHeader& expected,
    std::vector<std::vector<std::complex<double>>>& matrices,
    std::string& error);

bool write_finite_field_link_gradients(
    const std::string& path, const FiniteFieldLinkRankHeader& header,
    const std::vector<FiniteFieldDerivativeEntry>& entries, std::string& error);
bool read_finite_field_link_gradients(
    const std::string& path, const FiniteFieldLinkRankHeader& expected,
    std::vector<FiniteFieldDerivativeEntry>& entries, std::string& error);

bool ensure_finite_field_cache_directory(
    const std::string& directory, std::string& error);

} // namespace hamilt

#endif
