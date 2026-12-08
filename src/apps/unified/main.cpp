// Windows port addition: one binary for all three entry points (busybox style).
//   ninfer-omni.exe serve [model.ninfer] [options]
//   ninfer-omni.exe chat  [model.ninfer] [options]
//   ninfer-omni.exe perplexity [options]
// The original per-app executables are untouched; this only merges their mains.
#include <cstring>
#include <iostream>
#include <string_view>

// No process-level latency tuning lives here; the two Windows knobs that looked tempting were both
// measured as neutral on this box (RTX 5090, driver 621.24, CUDA 13.5) and are left out so the port
// does not carry unverified scheduler behaviour:
//   * timeBeginPeriod(1), to sharpen the 1 ms idle wait in the engine worker; and
//   * SetProcessInformation(ProcessPowerThrottling) clearing PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
//     for the thread that spins while polling CUDA completions.
// The A/B that settled it: one server, 47 GB free RAM, start-qwen4.bat config on port 8080, repo
// fixtures through accept-probe.py -- without the knob 1,038 tok/s at C=1 and 2,748 tok/s aggregate at
// C=4; with it 1,115-1,118 at C=1 and 2,688-2,760 at C=4. Nothing outside noise, so the plain
// dispatcher stays. An earlier "2x regression" reading of the same code was a measurement artifact: a
// second engine instance was still resident, and free RAM was the real variable (see notes in
// qwen4-20261205/acceptance-findings.md).

int cli_app_main(int argc, char** argv);
int serve_app_main(int argc, char** argv);
int perplexity_app_main(int argc, char** argv);

namespace {

void usage(std::ostream& out) {
    out << "ninfer (unified) - one binary, three entry points\n"
           "  ninfer serve      [model.ninfer] [options]   OpenAI-compatible server\n"
           "  ninfer chat       [model.ninfer] [options]   interactive chat CLI\n"
           "  ninfer perplexity [options]                  corpus perplexity scoring\n"
           "Pass --help after a subcommand for its full option list.\n";
}

// argv: [exe, subcommand, rest...] -> present [exe, rest...] to the sub-app.
int dispatch(int (*entry)(int, char**), int argc, char** argv) {
    argv[1] = argv[0];
    return entry(argc - 1, argv + 1);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage(std::cerr);
        return 2;
    }
    const std::string_view command{argv[1]};
    if (command == "serve") { return dispatch(&serve_app_main, argc, argv); }
    if (command == "chat") { return dispatch(&cli_app_main, argc, argv); }
    if (command == "perplexity") { return dispatch(&perplexity_app_main, argc, argv); }
    if (command == "--help" || command == "-h" || command == "help") {
        usage(std::cout);
        return 0;
    }
    std::cerr << "ninfer: unknown subcommand '" << command << "'\n";
    usage(std::cerr);
    return 2;
}
