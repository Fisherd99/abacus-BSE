#include <gtest/gtest.h>

#include "source_lcao/finite_field_lcao_link_io.h"

#include "source_base/fs_compat.h"

#include <complex>
#include <cstdio>
#include <string>
#include <vector>

namespace
{

using Complex = std::complex<double>;

hamilt::FiniteFieldLinkCacheHeader make_metadata(const std::string& kind,
                                                 const bool calculate_forces)
{
    hamilt::FiniteFieldLinkCacheHeader header;
    header.kind = kind;
    header.direction = 2;
    header.mesh[0] = 4;
    header.mesh[1] = 4;
    header.mesh[2] = 3;
    header.points_per_string = 5;
    header.nks = 48;
    header.basis_size = 32;
    header.global_rows = 32;
    header.global_columns = 32;
    header.block_size = 8;
    header.dim0 = 2;
    header.dim1 = 2;
    header.communicator_size = 4;
    header.nat = 2;
    header.calculate_forces = calculate_forces;
    header.overlap_backend = "rayleigh_expansion";
    header.rayleigh_lmax = 6;
    header.geometry_hash = "0123456789abcdef";
    header.kpoints_hash = "1111111111111111";
    header.strings_hash = "2222222222222222";
    header.layout_hash = "3333333333333333";
    return header;
}

hamilt::FiniteFieldLinkRankHeader make_rank(
    const hamilt::FiniteFieldLinkCacheHeader& metadata, const int rank_index,
    const int entry_count, const std::string& local_layout_hash)
{
    hamilt::FiniteFieldLinkRankHeader header;
    header.kind = metadata.kind;
    header.direction = metadata.direction;
    header.rank_index = rank_index;
    header.matrix_count = metadata.nks;
    header.local_size = 64;
    header.row_size = 8;
    header.col_size = 8;
    header.global_rows = metadata.global_rows;
    header.global_columns = metadata.global_columns;
    header.entry_count = entry_count;
    header.local_layout_hash = local_layout_hash;
    header.key_hash = hamilt::finite_field_link_metadata_key_hash(metadata);
    return header;
}

std::string test_directory(const std::string& name)
{
    return std::string(::testing::TempDir()) + "/abacus_ff_link_io_" + name;
}

void remove_file(const std::string& path)
{
    std::remove(path.c_str());
}

} // namespace

TEST(FiniteFieldStableHash, ProducesDeterministicDistinctValues)
{
    hamilt::FiniteFieldStableHash first;
    first.add_int(3);
    first.add_long_long(7);
    first.add_bool(true);
    first.add_double(1.5);
    first.add_string("abc");

    hamilt::FiniteFieldStableHash second;
    second.add_int(3);
    second.add_long_long(7);
    second.add_bool(true);
    second.add_double(1.5);
    second.add_string("abc");

    hamilt::FiniteFieldStableHash different;
    different.add_int(3);
    different.add_long_long(8);
    different.add_bool(true);
    different.add_double(1.5);
    different.add_string("abc");

    EXPECT_EQ(first.hex(), second.hex());
    EXPECT_NE(first.hex(), different.hex());
    EXPECT_EQ(first.hex().size(), 16u);
}

TEST(FiniteFieldLinkCacheMetadata, FormatsParsesAndMatches)
{
    const hamilt::FiniteFieldLinkCacheHeader expected
        = make_metadata("links", false);
    const std::string text
        = hamilt::format_finite_field_link_metadata(expected);
    hamilt::FiniteFieldLinkCacheHeader parsed;
    std::string error;
    ASSERT_TRUE(hamilt::parse_finite_field_link_metadata(
        text, "links", parsed, error))
        << error;
    EXPECT_TRUE(hamilt::finite_field_link_metadata_matches(
        parsed, expected, error))
        << error;

    hamilt::FiniteFieldLinkCacheHeader changed = expected;
    changed.geometry_hash = "ffffffffffffffff";
    EXPECT_FALSE(hamilt::finite_field_link_metadata_matches(
        parsed, changed, error));
    EXPECT_NE(error.find("geometry_hash"), std::string::npos);

    EXPECT_FALSE(hamilt::parse_finite_field_link_metadata(
        text, "gradients", parsed, error));
    EXPECT_FALSE(hamilt::parse_finite_field_link_metadata(
        "wrong_magic\nend_header\n", "links", parsed, error));
    const std::string key = hamilt::finite_field_link_metadata_key_hash(expected);
    EXPECT_EQ(key.size(), 16u);
    EXPECT_NE(key, hamilt::finite_field_link_metadata_key_hash(changed));
}

TEST(FiniteFieldLinkRankHeader, ValidatesKeyHash)
{
    const hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata("links", false);
    const hamilt::FiniteFieldLinkRankHeader expected
        = make_rank(metadata, 1, 0, "layout_a");
    const std::string text
        = hamilt::format_finite_field_link_rank_header(expected);
    hamilt::FiniteFieldLinkRankHeader parsed;
    std::string error;
    ASSERT_TRUE(hamilt::parse_finite_field_link_rank_header(
        text, expected, parsed, error))
        << error;

    hamilt::FiniteFieldLinkRankHeader wrong_key = expected;
    wrong_key.key_hash = "0000000000000000";
    EXPECT_FALSE(hamilt::parse_finite_field_link_rank_header(
        text, wrong_key, parsed, error));
    EXPECT_NE(error.find("key_hash"), std::string::npos);
}

TEST(FiniteFieldLinkCacheIo, WritesReadsAndRejectsCorruption)
{
    const std::string directory = test_directory("links");
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;

    hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata("links", false);
    metadata.nks = 2;
    hamilt::FiniteFieldLinkRankHeader rank
        = make_rank(metadata, 0, 0, "layout_a");
    rank.local_size = 4;
    std::vector<std::vector<Complex>> matrices(
        2, std::vector<Complex>(4, Complex(0.0, 0.0)));
    matrices[0][0] = Complex(1.0, -2.0);
    matrices[0][3] = Complex(3.0, 0.5);
    matrices[1][1] = Complex(-4.0, 6.0);

    const std::string metadata_path = directory + "/links.meta";
    const std::string rank_path = directory + "/links_rank_0.bin";
    ASSERT_TRUE(hamilt::write_finite_field_link_metadata(
        metadata_path, metadata, error))
        << error;
    ASSERT_TRUE(hamilt::write_finite_field_link_matrices(
        rank_path, rank, matrices, error))
        << error;

    hamilt::FiniteFieldLinkCacheHeader read_metadata;
    ASSERT_TRUE(hamilt::read_finite_field_link_metadata(
        metadata_path, "links", read_metadata, error))
        << error;
    EXPECT_TRUE(hamilt::finite_field_link_metadata_matches(
        read_metadata, metadata, error))
        << error;

    std::vector<std::vector<Complex>> read_matrices;
    ASSERT_TRUE(hamilt::read_finite_field_link_matrices(
        rank_path, rank, read_matrices, error))
        << error;
    ASSERT_EQ(read_matrices.size(), matrices.size());
    for (std::size_t matrix_index = 0; matrix_index < matrices.size();
         ++matrix_index)
    {
        EXPECT_EQ(read_matrices[matrix_index], matrices[matrix_index]);
    }

    hamilt::FiniteFieldLinkRankHeader wrong_layout = rank;
    wrong_layout.local_layout_hash = "layout_b";
    EXPECT_FALSE(hamilt::read_finite_field_link_matrices(
        rank_path, wrong_layout, read_matrices, error));

    {
        std::FILE* file = std::fopen(rank_path.c_str(), "wb");
        ASSERT_NE(file, nullptr);
        std::fputs("short", file);
        std::fclose(file);
    }
    EXPECT_FALSE(hamilt::read_finite_field_link_matrices(
        rank_path, rank, read_matrices, error));

    remove_file(rank_path);
    remove_file(metadata_path);
    std::remove(directory.c_str());
}

TEST(FiniteFieldLinkCacheIo, WritesReadsAndValidatesGradients)
{
    const std::string directory = test_directory("gradients");
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;

    hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata("gradients", true);
    metadata.nks = 2;
    metadata.global_rows = 2;
    metadata.global_columns = 2;
    const hamilt::FiniteFieldLinkRankHeader rank
        = make_rank(metadata, 0, 2, "layout_a");
    std::vector<hamilt::FiniteFieldDerivativeEntry> entries(2);
    entries[0].index = 1;
    entries[0].matrices.assign(
        2, std::vector<Complex>(4, Complex(1.0, 2.0)));
    entries[1].index = 4;
    entries[1].matrices.assign(
        2, std::vector<Complex>(4, Complex(-1.0, 0.5)));
    entries[1].matrices[1][3] = Complex(9.0, -3.0);

    const std::string metadata_path = directory + "/gradients.meta";
    const std::string rank_path = directory + "/gradients_rank_0.bin";
    ASSERT_TRUE(hamilt::write_finite_field_link_metadata(
        metadata_path, metadata, error))
        << error;
    ASSERT_TRUE(hamilt::write_finite_field_link_gradients(
        rank_path, rank, entries, error))
        << error;

    std::vector<hamilt::FiniteFieldDerivativeEntry> read_entries;
    ASSERT_TRUE(hamilt::read_finite_field_link_gradients(
        rank_path, rank, read_entries, error))
        << error;
    ASSERT_EQ(read_entries.size(), entries.size());
    for (std::size_t entry_index = 0; entry_index < entries.size();
         ++entry_index)
    {
        EXPECT_EQ(read_entries[entry_index].index, entries[entry_index].index);
        EXPECT_EQ(read_entries[entry_index].matrices,
                  entries[entry_index].matrices);
    }

    std::vector<hamilt::FiniteFieldDerivativeEntry> unordered(2);
    unordered[0].index = 4;
    unordered[0].matrices = entries[0].matrices;
    unordered[1].index = 1;
    unordered[1].matrices = entries[0].matrices;
    EXPECT_FALSE(hamilt::write_finite_field_link_gradients(
        directory + "/invalid.bin", rank, unordered, error));

    hamilt::FiniteFieldLinkRankHeader wrong_key = rank;
    wrong_key.key_hash = "0000000000000000";
    EXPECT_FALSE(hamilt::read_finite_field_link_gradients(
        rank_path, wrong_key, read_entries, error));

    remove_file(rank_path);
    remove_file(directory + "/invalid.bin");
    remove_file(metadata_path);
    std::remove(directory.c_str());
}

TEST(FiniteFieldLinkCacheIo, AtomicWritesIgnoreLegacyTemporaryCollision)
{
    const std::string directory = test_directory("atomic");
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;

    const hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata("links", false);
    const std::string metadata_path = directory + "/links.meta";
    const std::string legacy_temporary_path = metadata_path + ".tmp";
    ASSERT_EQ(ModuleBase::make_directory(legacy_temporary_path), 0);

    ASSERT_TRUE(hamilt::write_finite_field_link_metadata(
        metadata_path, metadata, error))
        << error;
    hamilt::FiniteFieldLinkCacheHeader read_metadata;
    ASSERT_TRUE(hamilt::read_finite_field_link_metadata(
        metadata_path, "links", read_metadata, error))
        << error;
    EXPECT_TRUE(hamilt::finite_field_link_metadata_matches(
        read_metadata, metadata, error))
        << error;

    std::remove(metadata_path.c_str());
    std::remove(legacy_temporary_path.c_str());
    std::remove(directory.c_str());
}

TEST(FiniteFieldLinkCacheIo, EnsuresNestedDirectories)
{
    const std::string root = test_directory("nested");
    const std::string directory = root + "/one/two";
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;
    EXPECT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;
    EXPECT_FALSE(hamilt::ensure_finite_field_cache_directory("", error));

    std::remove(directory.c_str());
    std::remove((root + "/one").c_str());
    std::remove(root.c_str());
}
