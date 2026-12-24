#include <gtest/gtest.h>

#include "source_lcao/module_finite_field/finite_field_lcao_link_io.h"

#include "source_base/fs_compat.h"

#include <complex>
#include <cstdio>
#include <string>
#include <vector>

namespace
{

using Complex = std::complex<double>;

hamilt::FiniteFieldLinkCacheHeader make_metadata()
{
    hamilt::FiniteFieldLinkCacheHeader header;
    header.direction = 2;
    header.mesh[0] = 4;
    header.mesh[1] = 4;
    header.mesh[2] = 3;
    header.points_per_string = 5;
    header.nks = 2;
    header.basis_size = 4;
    header.global_rows = 4;
    header.global_columns = 3;
    header.nat = 2;
    header.overlap_backend = "rayleigh_expansion";
    header.rayleigh_lmax = 6;
    header.geometry_hash = "0123456789abcdef";
    header.kpoints_hash = "1111111111111111";
    header.strings_hash = "2222222222222222";
    return header;
}

hamilt::FiniteFieldLinkDataHeader make_data(
    const hamilt::FiniteFieldLinkCacheHeader& metadata)
{
    hamilt::FiniteFieldLinkDataHeader header;
    header.direction = metadata.direction;
    header.matrix_count = metadata.nks;
    header.global_rows = metadata.global_rows;
    header.global_columns = metadata.global_columns;
    header.key_hash = hamilt::finite_field_link_metadata_key_hash(metadata);
    return header;
}

hamilt::FiniteFieldLinkLayout make_layout(
    const std::vector<int>& rows, const std::vector<int>& columns)
{
    hamilt::FiniteFieldLinkLayout layout;
    layout.global_rows = 4;
    layout.global_columns = 3;
    layout.local_rows = rows;
    layout.local_cols = columns;
    return layout;
}

Complex global_entry(const int matrix_index, const int row, const int column)
{
    return Complex(matrix_index * 100 + column * 10 + row,
                   -matrix_index * 7 - column - row);
}

std::vector<std::vector<Complex>> make_global_matrices()
{
    std::vector<std::vector<Complex>> matrices(
        2, std::vector<Complex>(12, Complex(0.0, 0.0)));
    for (int matrix_index = 0; matrix_index < 2; ++matrix_index)
    {
        for (int column = 0; column < 3; ++column)
        {
            for (int row = 0; row < 4; ++row)
            {
                matrices[matrix_index][column * 4 + row]
                    = global_entry(matrix_index, row, column);
            }
        }
    }
    return matrices;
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
    first.add_double(1.5);
    first.add_string("abc");

    hamilt::FiniteFieldStableHash second;
    second.add_int(3);
    second.add_double(1.5);
    second.add_string("abc");

    hamilt::FiniteFieldStableHash different;
    different.add_int(4);
    different.add_double(1.5);
    different.add_string("abc");

    EXPECT_EQ(first.hex(), second.hex());
    EXPECT_NE(first.hex(), different.hex());
    EXPECT_EQ(first.hex().size(), 16u);
}

TEST(FiniteFieldLinkCacheMetadata, FormatsParsesAndMatches)
{
    const hamilt::FiniteFieldLinkCacheHeader expected
        = make_metadata();
    const std::string text
        = hamilt::format_finite_field_link_metadata(expected);
    hamilt::FiniteFieldLinkCacheHeader parsed;
    std::string error;
    ASSERT_TRUE(hamilt::parse_finite_field_link_metadata(
        text, parsed, error))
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
        "wrong_magic\nend_header\n", parsed, error));
    const std::string key = hamilt::finite_field_link_metadata_key_hash(expected);
    EXPECT_EQ(key.size(), 16u);
    EXPECT_NE(key, hamilt::finite_field_link_metadata_key_hash(changed));
}

TEST(FiniteFieldLinkDataHeader, FormatsParsesAndMatches)
{
    const hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata();
    const hamilt::FiniteFieldLinkDataHeader expected = make_data(metadata);
    const std::string text
        = hamilt::format_finite_field_link_data_header(expected);
    hamilt::FiniteFieldLinkDataHeader parsed;
    std::string error;
    ASSERT_TRUE(hamilt::parse_finite_field_link_data_header(
        text, expected, parsed, error))
        << error;

    hamilt::FiniteFieldLinkDataHeader wrong_key = expected;
    wrong_key.key_hash = "0000000000000000";
    EXPECT_FALSE(hamilt::parse_finite_field_link_data_header(
        text, wrong_key, parsed, error));
    EXPECT_NE(error.find("key_hash"), std::string::npos);
}

TEST(FiniteFieldLinkCacheIo, GlobalMatricesAreLayoutIndependent)
{
    const std::string directory = test_directory("global");
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;

    const hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata();
    const hamilt::FiniteFieldLinkDataHeader header = make_data(metadata);
    const std::vector<std::vector<Complex>> matrices = make_global_matrices();
    const hamilt::FiniteFieldLinkLayout full_layout
        = make_layout({0, 1, 2, 3}, {0, 1, 2});
    const std::string data_path = directory + "/links.bin";
    ASSERT_TRUE(hamilt::write_finite_field_link_global_matrices(
        data_path, header, full_layout, matrices, error))
        << error;

    const hamilt::FiniteFieldLinkLayout first_layout
        = make_layout({0, 2}, {0, 2});
    std::vector<std::vector<Complex>> first_read;
    ASSERT_TRUE(hamilt::read_finite_field_link_global_matrices(
        data_path, header, first_layout, first_read, error))
        << error;
    ASSERT_EQ(first_read.size(), 2u);
    for (int matrix_index = 0; matrix_index < 2; ++matrix_index)
    {
        ASSERT_EQ(first_read[matrix_index].size(), 4u);
        EXPECT_EQ(first_read[matrix_index][0], global_entry(matrix_index, 0, 0));
        EXPECT_EQ(first_read[matrix_index][1], global_entry(matrix_index, 2, 0));
        EXPECT_EQ(first_read[matrix_index][2], global_entry(matrix_index, 0, 2));
        EXPECT_EQ(first_read[matrix_index][3], global_entry(matrix_index, 2, 2));
    }

    const hamilt::FiniteFieldLinkLayout second_layout
        = make_layout({1, 3}, {1});
    std::vector<std::vector<Complex>> second_read;
    ASSERT_TRUE(hamilt::read_finite_field_link_global_matrices(
        data_path, header, second_layout, second_read, error))
        << error;
    for (int matrix_index = 0; matrix_index < 2; ++matrix_index)
    {
        ASSERT_EQ(second_read[matrix_index].size(), 2u);
        EXPECT_EQ(second_read[matrix_index][0], global_entry(matrix_index, 1, 1));
        EXPECT_EQ(second_read[matrix_index][1], global_entry(matrix_index, 3, 1));
    }

    hamilt::FiniteFieldLinkDataHeader wrong_key = header;
    wrong_key.key_hash = "ffffffffffffffff";
    std::vector<std::vector<Complex>> rejected;
    EXPECT_FALSE(hamilt::read_finite_field_link_global_matrices(
        data_path, wrong_key, full_layout, rejected, error));

    {
        std::FILE* file = std::fopen(data_path.c_str(), "wb");
        ASSERT_NE(file, nullptr);
        std::fputs("short", file);
        std::fclose(file);
    }
    EXPECT_FALSE(hamilt::read_finite_field_link_global_matrices(
        data_path, header, full_layout, rejected, error));

    remove_file(data_path);
    std::remove(directory.c_str());
}

TEST(FiniteFieldLinkCacheIo, SerialCacheRoundTrip)
{
    const std::string directory = test_directory("serial");
    std::string error;
    const hamilt::FiniteFieldLinkCacheHeader metadata
        = make_metadata();
    const std::vector<std::vector<Complex>> matrices = make_global_matrices();
    const hamilt::FiniteFieldLinkLayout full_layout
        = make_layout({0, 1, 2, 3}, {0, 1, 2});
    ASSERT_TRUE(hamilt::store_finite_field_link_cache_serial(
        directory, metadata, full_layout, matrices, error))
        << error;

    std::vector<std::vector<Complex>> loaded;
    ASSERT_TRUE(hamilt::load_finite_field_link_cache_serial(
        directory, metadata, full_layout, loaded, error))
        << error;
    EXPECT_EQ(loaded, matrices);

    const hamilt::FiniteFieldLinkLayout partial_layout
        = make_layout({1, 3}, {0, 2});
    ASSERT_TRUE(hamilt::load_finite_field_link_cache_serial(
        directory, metadata, partial_layout, loaded, error))
        << error;
    for (int matrix_index = 0; matrix_index < 2; ++matrix_index)
    {
        ASSERT_EQ(loaded[matrix_index].size(), 4u);
        EXPECT_EQ(loaded[matrix_index][0], global_entry(matrix_index, 1, 0));
        EXPECT_EQ(loaded[matrix_index][1], global_entry(matrix_index, 3, 0));
        EXPECT_EQ(loaded[matrix_index][2], global_entry(matrix_index, 1, 2));
        EXPECT_EQ(loaded[matrix_index][3], global_entry(matrix_index, 3, 2));
    }

    hamilt::FiniteFieldLinkCacheHeader changed = metadata;
    changed.geometry_hash = "ffffffffffffffff";
    EXPECT_FALSE(hamilt::load_finite_field_link_cache_serial(
        directory, changed, full_layout, loaded, error));

    const std::string data_path = directory + "/links.bin";
    {
        std::FILE* file = std::fopen(data_path.c_str(), "wb");
        ASSERT_NE(file, nullptr);
        std::fputs("short", file);
        std::fclose(file);
    }
    EXPECT_FALSE(hamilt::load_finite_field_link_cache_serial(
        directory, metadata, full_layout, loaded, error));

    remove_file(data_path);
    remove_file(directory + "/links.meta");
    std::remove(directory.c_str());
}

TEST(FiniteFieldLinkCacheIo, AtomicWritesIgnoreStaleTemporaryPath)
{
    const std::string directory = test_directory("atomic");
    std::string error;
    ASSERT_TRUE(hamilt::ensure_finite_field_cache_directory(directory, error))
        << error;

    const hamilt::FiniteFieldLinkCacheHeader metadata = make_metadata();
    const std::string metadata_path = directory + "/links.meta";
    // Older writers used a fixed ".tmp" suffix; a stale path with that name
    // must not interfere with the unique temporary files used by atomic writes.
    const std::string stale_temporary_path = metadata_path + ".tmp";
    ASSERT_EQ(ModuleBase::make_directory(stale_temporary_path), 0);

    ASSERT_TRUE(hamilt::write_finite_field_link_metadata(
        metadata_path, metadata, error))
        << error;
    hamilt::FiniteFieldLinkCacheHeader read_metadata;
    ASSERT_TRUE(hamilt::read_finite_field_link_metadata(
        metadata_path, read_metadata, error))
        << error;
    EXPECT_TRUE(hamilt::finite_field_link_metadata_matches(
        read_metadata, metadata, error))
        << error;

    std::remove(metadata_path.c_str());
    std::remove(stale_temporary_path.c_str());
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

#ifdef __MPI
TEST(FiniteFieldLinkCacheMpi, ChangesProcessCount)
{
    MPI_Init(nullptr, nullptr);
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2)
    {
        MPI_Finalize();
        GTEST_SKIP() << "requires two MPI processes";
    }

    const std::string directory = test_directory("mpi_roundtrip");
    const auto metadata = make_metadata();
    const auto full = make_layout({0, 1, 2, 3}, {0, 1, 2});
    const auto global = make_global_matrices();
    const auto local = make_layout({rank, rank + 2}, {0, 1, 2});
    std::string error;

    int stored = 0;
    if (rank == 0)
    {
        stored = hamilt::store_finite_field_link_cache_mpi(
            MPI_COMM_SELF, directory, metadata, full, global, error);
    }
    MPI_Bcast(&stored, 1, MPI_INT, 0, MPI_COMM_WORLD);
    EXPECT_TRUE(stored) << error;
    std::vector<std::vector<Complex>> local_matrices(metadata.nks);
    for (int k = 0; k < metadata.nks; ++k)
    {
        for (int column : local.local_cols)
        {
            for (int row : local.local_rows)
            {
                local_matrices[k].push_back(global_entry(k, row, column));
            }
        }
    }
    std::vector<std::vector<Complex>> matrices;
    if (stored)
    {
        EXPECT_TRUE(hamilt::load_finite_field_link_cache_mpi(
            MPI_COMM_WORLD, directory, metadata, local, matrices, error)) << error;
        EXPECT_EQ(local_matrices, matrices);
    }

    // Verify the collective write independently of the MPI file view.
    const bool distributed_store = hamilt::store_finite_field_link_cache_mpi(
        MPI_COMM_WORLD, directory, metadata, local, local_matrices, error);
    EXPECT_TRUE(distributed_store) << error;
    if (rank == 0 && distributed_store)
    {
        EXPECT_TRUE(hamilt::load_finite_field_link_cache_serial(
            directory, metadata, full, matrices, error)) << error;
        EXPECT_EQ(global, matrices);
    }
    if (rank == 0)
    {
        remove_file(directory + "/links.meta");
        remove_file(directory + "/links.bin");
        std::remove(directory.c_str());
    }
    MPI_Finalize();
}
#endif
