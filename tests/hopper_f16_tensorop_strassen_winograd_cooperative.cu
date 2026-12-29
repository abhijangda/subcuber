#include "cuda/kernels/hopper/strassen_winograd/hopper_f16_sw_kernel_presum_cooperative_full_fusion_tma_reduce.cuh"

#include "base_test.cuh"

class F16HopperStrassenWinogradCooperativeTest : public testing::TestWithParam<strassen_tests::TestCase> {};

static std::vector<strassen_tests::TestCase> test_cases() {
	std::vector<strassen_tests::TestCase> cases = {
		{{8192, 8192, 8192}, 1, 1, "8192x8192x8192 split_k=1"},
		{{12288, 12288, 8192}, 1, 1, "12288x12288x8192 split_k=1"},
		{{6144, 8192, 4096}, 1, 1, "6144x8192x4096 split_k=1"},
	};

	return cases;
}

TEST_P(F16HopperStrassenWinogradCooperativeTest, MatchesReference_TTT) {
	strassen_tests::run_gtest_case<HopperF16InterleavedPresumCooperativeMaxFusion_4x256_4x256_OptNo<cutlass::layout::RowMajor, cutlass::layout::RowMajor>, ElementA, ElementB, ElementC>(GetParam());
}

TEST_P(F16HopperStrassenWinogradCooperativeTest, MatchesReference_TNT) {
	strassen_tests::run_gtest_case<HopperF16InterleavedPresumCooperativeMaxFusion_4x256_4x256_OptNo<cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>, ElementA, ElementB, ElementC>(GetParam());
}

TEST_P(F16HopperStrassenWinogradCooperativeTest, KernelPresumFullFusionMatchesReference_TTT) {
	strassen_tests::run_gtest_case<HopperF16SwKernelPresumCooperativeFullFusionTmaReduce_2x256_2x256_OptNo_1x2_TTT, ElementA, ElementB, ElementD>(GetParam());
}

TEST_P(F16HopperStrassenWinogradCooperativeTest, KernelPresumFullFusionMatchesReference_TNT) {
	strassen_tests::run_gtest_case<HopperF16SwKernelPresumCooperativeFullFusionTmaReduce_2x256_4x128_OptNo_1x2_TNT, ElementA, ElementB, ElementD>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    ,
	F16HopperStrassenWinogradCooperativeTest,
	testing::ValuesIn(test_cases()),
	strassen_tests::gtest_case_name);

int main(int argc, char **argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}