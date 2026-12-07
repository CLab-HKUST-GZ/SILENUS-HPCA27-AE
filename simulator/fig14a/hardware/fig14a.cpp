#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>

#include "model_trace_sim.hpp"

using namespace silenus;

namespace {

struct Options {
    std::string model, compact, binary, sparsity;
    std::filesystem::path out_dir = "results/fig14a";
    int threads = 16;
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            std::cout << "Usage: silenus_fig14a --model llama|glm --compact FILE --bin FILE "
                         "--sparsity_json FILE [--out_dir DIR] [--threads N]\n";
            std::exit(0);
        }
        if (i + 1 == argc) throw std::runtime_error("Missing value for " + key);
        const std::string val = argv[++i];
        if (key == "--model") opt.model = val;
        else if (key == "--compact") opt.compact = val;
        else if (key == "--bin") opt.binary = val;
        else if (key == "--sparsity_json") opt.sparsity = val;
        else if (key == "--out_dir") opt.out_dir = val;
        else if (key == "--threads") opt.threads = std::stoi(val);
        else throw std::runtime_error("Unknown option " + key);
    }
    if ((opt.model != "llama" && opt.model != "glm") || opt.compact.empty() ||
        opt.binary.empty() || opt.sparsity.empty() || opt.threads <= 0) {
        throw std::runtime_error("Invalid Fig. 14(a) input; see --help");
    }
    return opt;
}

void run(const Options& opt) {
    omp_set_num_threads(opt.threads);
    auto tr = CompactModelTrace::load(opt.compact, /*strict=*/true);
    const bool glm = opt.model == "glm";
    if (tr.num_layers != (glm ? 40U : 32U) || tr.num_q_heads != 32 ||
        tr.num_kv_heads != (glm ? 4U : 8U) || tr.head_dim != 128 ||
        tr.hidden_size != 4096 || tr.intermediate_size != (glm ? 13696U : 14336U)) {
        throw std::runtime_error("Trace dimensions disagree with the requested model");
    }
    if (tr.seq_len % 16 != 0) throw std::runtime_error("Fig. 14(a) requires a 16-token aligned trace");
    if (validate_figure_binary(opt.binary, tr, /*verify_v3_ambs_spills=*/glm)) {
        for (auto& head : tr.heads) {
            if (head.kind == 1) head.ambs_spills_verified = true;
        }
    }
    const auto audit = run_binary_trace_audit(
        opt.binary, tr.num_layers, tr.num_q_heads, /*enable_hotq=*/true, /*max_seq_len_crop=*/0, /*count_causal_diagonal=*/true);
    if (!audit.bit_transpose_verified || audit.bs_useful_blocks <= 0 || audit.vs_useful_pairs <= 0) {
        throw std::runtime_error("Binary mask audit failed");
    }

    const auto measured = MeasuredSparsitySummary::load_from_json(opt.sparsity);
    const auto* m = measured.for_seq_len(tr.seq_len);
    if (!m || m->minference_attn_pct <= 0 || m->xattention_attn_pct <= 0 || m->prism_attn_pct <= 0) {
        throw std::runtime_error("Fig. 14(a) requires software baseline measurements for the input length");
    }

    const HostGPURooflineSpec gpu{};
    const CRTFStatsSpec crtf{};
    const auto bf16 = simulate_silenus_model(SILENUSCoreSpec::make_16b(), crtf, gpu, tr,
                                              ExecPolicy::Sparse, &audit);
    const auto int8 = simulate_silenus_model(SILENUSCoreSpec::make_int8(), crtf, gpu, tr,
                                              ExecPolicy::Sparse, &audit);
    const auto minf = simulate_software_sparse_baseline("MInference", tr, gpu, m->minference_attn_pct);
    const auto xattn = simulate_software_sparse_baseline("XAttention", tr, gpu, m->xattention_attn_pct);
    const auto prism = simulate_software_sparse_baseline("PRISM", tr, gpu, m->prism_attn_pct);
    std::filesystem::create_directories(opt.out_dir);
    std::ofstream out(opt.out_dir / "fig14a_compute_memory_reduction.csv");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(12)
        << "model,workload,seq_len,precision,method,raw_compute_pct,hbm_gb,"
           "silenus_prediction_pct\n";
    const auto row = [&](const char* precision, const std::string& name, double compute,
                         double hbm, double prediction = 0.0) {
        out << opt.model << ",ruler," << tr.seq_len << ',' << precision << ',' << name << ','
            << compute << ',' << hbm
            << ',' << prediction << '\n';
    };
    for (const auto& b : {xattn, minf, prism}) {
        row("BF16", b.name, b.raw_compute_pct_vs_dense, b.total_hbm_gb);
    }
    // Each retained 16x16 block on the causal diagonal includes 120 masked pairs.
    const double masked_diagonal_pct = 100.0 * audit.bs_diagonal_blocks * 120.0 /
        (0.5 * tr.seq_len * (tr.seq_len + 1.0) * tr.heads.size());
    const auto silenus_row = [&](const char* precision, const char* name, const auto& sim) {
        const double projection = sim.core.is_int8 ? 0.0 : sim.proj_qkv_gb;
        const double trace = projection + sim.trace_pred_gb + sim.trace_formal_gb;
        const double useful = sim.useful_compute_pct - masked_diagonal_pct;
        row(precision, name, useful, trace,
            sim.core.is_int8 ? 0.0 : sim.prediction_compute_pct);
    };
    silenus_row("BF16", "SILENUS", bf16);
    silenus_row("INT8", "SILENUS-INT8", int8);

    std::ofstream ledger(opt.out_dir / "fig14a_silenus_hbm_components.csv");
    ledger.exceptions(std::ios::failbit | std::ios::badbit);
    ledger << std::setprecision(12)
           << "model,seq_len,precision,projection_gb,trace_prediction_gb,trace_formal_gb\n";
    for (const auto* sim : {&bf16, &int8}) {
        ledger << opt.model << ',' << tr.seq_len << ',' << (sim->core.is_int8 ? "INT8" : "BF16") << ','
               << (sim->core.is_int8 ? 0.0 : sim->proj_qkv_gb) << ','
               << sim->trace_pred_gb << ',' << sim->trace_formal_gb << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        run(parse_args(argc, argv));
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << '\n';
        return 1;
    }
}

