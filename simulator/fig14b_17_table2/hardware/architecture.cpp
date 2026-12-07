#include <iomanip>
#include "model_trace_sim.hpp"

using namespace silenus;

void row(const std::string& figure, const std::string& group, const std::string& series, double value) {
    std::cout << figure << ',' << group << ',' << series << ',' << value << '\n';
}

void prediction(const std::string& group, const PredictionAblationMetrics& p) {
    row("fig17",group,"block/Baseline",p.block_baseline_topp_gb);
    row("fig17",group,"block/+AMBS",p.block_silenus_ambs_gb);
    row("fig17",group,"vs/Baseline",p.vs_baseline_2pass_gb);
    row("fig17",group,"vs/+S&C",p.vs_plus_sc_gb);
    row("fig17",group,"vs/+CRTF",p.vs_plus_sc_crtf_gb);
}

void table(const std::string& model, const FullModelSimResult& result) {
    // Table II uses formal attention and exposed prediction cycles for every policy.
    row("table2",model,result.policy_name + "/formal",result.attn_only_cycles);
    row("table2",model,result.policy_name + "/prediction",result.exposed_pred_cyc);
}

PredictionAblationMetrics predict(const CompactModelTrace& trace, const FullModelSimResult& result) {
    return compute_prediction_ablation(result.num_bs_heads, result.avg_bs_density,
        result.num_vs_heads, result.avg_vs_density, trace.seq_len, CRTFStatsSpec{}, 0., 0., 0.);
}

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(16) << "figure,group,series,raw_value\n";
        if (argc < 3) throw std::runtime_error("Usage: architecture llama|glm COMPACT BIN or architecture glm1m STATS");
        const std::string model = argv[1];
        if (model == "glm1m" && argc == 3) {
            std::ifstream stream(argv[2]);
            uint32_t length = 0;
            int64_t block = 0, vs = 0;
            double bd = 0.0, vd = 0.0;
            if (!(stream >> length >> block >> bd >> vs >> vd) || length != 1048576 ||
                block + vs != 1280 || !(bd > 0 && bd <= 1 && vd > 0 && vd <= 1))
                throw std::runtime_error("Non-matching GLM 1M prediction statistics");
            prediction("GLM 1M", compute_prediction_ablation(block,bd,vs,vd,length,CRTFStatsSpec{},0.,0.,0.));
            return 0;
        }
        if ((model != "glm" && model != "llama") || argc != 4)
            throw std::runtime_error("Invalid architecture arguments");
        auto tr = CompactModelTrace::load(argv[2], true);
        if (tr.seq_len != 131072 || tr.num_q_heads != 32 || tr.head_dim != 128 ||
            tr.num_layers != (model == "llama" ? 32U : 40U))
            throw std::runtime_error("Expected native PG-19 128K trace");
        if (model == "glm" && validate_figure_binary(argv[3],tr,true)) {
            for (auto& head : tr.heads) if (head.kind == 1) head.ambs_spills_verified = true;
        }
        const auto audit = run_binary_trace_audit(argv[3],tr.num_layers,tr.num_q_heads,true);
        if (!audit.bit_transpose_verified || audit.bs_useful_blocks <= 0 || audit.vs_useful_pairs <= 0)
            throw std::runtime_error("128K binary mask audit failed");
        const auto core = SILENUSCoreSpec::make_16b();
        const auto core_int8 = SILENUSCoreSpec::make_int8();
        const CRTFStatsSpec crtf{};
        const HostGPURooflineSpec gpu{};
        const auto dense = simulate_silenus_model(core,crtf,gpu,tr,ExecPolicy::Dense);
        const auto sparse = simulate_silenus_model(core,crtf,gpu,tr,ExecPolicy::Sparse,&audit);
        const auto hybrid = simulate_silenus_model(core,crtf,gpu,tr,ExecPolicy::Hybrid,&audit);
        const std::string display = model == "glm" ? "GLM" : "Llama";
        table(display,dense);
        table(display,sparse);
        table(display,hybrid);
        prediction(display + " 128K", predict(tr,sparse));
        if (model == "glm") return 0;

        const auto half = tr.crop_prefix(65536U);
        const auto half_audit = run_binary_trace_audit(argv[3],tr.num_layers,tr.num_q_heads,true,half.seq_len);
        const auto half_sparse = simulate_silenus_model(core,crtf,gpu,half,ExecPolicy::Sparse,&half_audit);
        const auto int8_sparse = simulate_silenus_model(core_int8,crtf,gpu,tr,ExecPolicy::Sparse,&audit);
        prediction("Llama 64K", predict(half,half_sparse));

        row("fig14b", "64K", "SILENUS", half_sparse.e2e_prefill_sec);
        row("fig14b", "128K", "SILENUS", sparse.e2e_prefill_sec);

        const auto int8_dense = simulate_silenus_model(core_int8, crtf, gpu, tr, ExecPolicy::Dense);
        row("fig15", "SILENUS", "sparse", sparse.total_attn_cycles);
        row("fig15", "SILENUS", "dense", 1.);
        row("fig15", "SILENUS (INT8)", "sparse", int8_sparse.total_attn_cycles);
        row("fig15", "SILENUS (INT8)", "dense", 1.);

        row("fig16", "SILENUS", "area", dense.attn_only_cycles * core.total_area_mm2());
        row("fig16", "SILENUS", "power", dense.attn_only_cycles * core.total_power_w());
        row("fig16", "SILENUS (INT8)", "area", int8_dense.attn_only_cycles * core_int8.total_area_mm2());
        row("fig16", "SILENUS (INT8)", "power", int8_dense.attn_only_cycles * core_int8.total_power_w());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

