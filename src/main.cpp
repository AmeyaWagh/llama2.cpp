#include <cstdio>
#include <cstring>
#include <iostream>
#include <llama2cpp/llama2.hpp>
#include <llama2cpp/sampler.hpp>
#include <llama2cpp/tokenizer.hpp>
#include <llama2cpp/utils.hpp>

struct ConsoleArgs {
    // default parameters
    std::string checkpoint_path = "";  // e.g. out/model.bin
    std::string tokenizer_path = "";
    float temperature = 1.0f;               // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;                      // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;                        // number of steps to run for
    std::string prompt = "";                // prompt string
    unsigned long long rng_seed = 0;        // seed rng with time by default
    std::string mode = "generate";          // generate|chat|export
    std::string system_prompt = "";         // the (optional) system prompt to use in chat mode
    std::string export_dir = "";            // output directory for -m export
    int max_context = 4096;                 // limit of the context length for -f hf
    std::string checkpoint_format = "bin";  // bin|hf — bin: llama2.c <checkpoint> file; hf: HF config.json + model.safetensors dir

    static void error_usage() {
        std::cout << "Usage:   run <checkpoint> [options]\n" << std::endl;
        std::cout << "Example: run model.bin -n 256 -i \"Once upon a time\"\n" << std::endl;
        std::cout << "Options:\n" << std::endl;
        std::cout << "  -t <float>  temperature in [0,inf], default 1.0\n" << std::endl;
        std::cout << "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n" << std::endl;
        std::cout << "  -s <int>    random seed, default 0 = from the clock\n" << std::endl;
        std::cout << "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n" << std::endl;
        std::cout << "  -i <string> input prompt\n" << std::endl;
        std::cout << "  -z <string> path to tokenizer.bin, default: ../tokenizer.bin. Not needed for\n              HuggingFace models with a tokenizer.json\n"
                  << std::endl;
        std::cout << "  -c <int>    context length limit for -f hf, default 4096. More needs more memory\n" << std::endl;
        std::cout << "  -m <string> mode: generate|chat|export, default: generate\n" << std::endl;
        std::cout << "  -y <string> (optional) system prompt in chat mode\n" << std::endl;
        std::cout << "  -o <string> output directory for export mode\n" << std::endl;
        std::cout << "  -f <string> checkpoint format: bin|hf, default: bin. With -f hf, <checkpoint> is a\n"
                  << "              directory containing a HuggingFace config.json + safetensors files\n"
                  << std::endl;
        exit(EXIT_FAILURE);
    }

    void parse(int argc, char **argv) {
        // poor man's C++ argparse so we can override the defaults above from the command line
        if (argc >= 2) {
            checkpoint_path = std::string(argv[1]);
        } else {
            error_usage();
        }
        for (int i = 2; i < argc; i += 2) {
            // do some basic validation
            if (i + 1 >= argc) {
                error_usage();
            }  // must have arg after flag
            if (argv[i][0] != '-') {
                error_usage();
            }  // must start with dash
            if (strlen(argv[i]) != 2) {
                error_usage();
            }  // must be -x (one dash, one letter)
            // read in the args
            if (argv[i][1] == 't') {
                temperature = atof(argv[i + 1]);
            } else if (argv[i][1] == 'p') {
                topp = atof(argv[i + 1]);
            } else if (argv[i][1] == 's') {
                rng_seed = atoi(argv[i + 1]);
            } else if (argv[i][1] == 'n') {
                steps = atoi(argv[i + 1]);
            } else if (argv[i][1] == 'c') {
                max_context = atoi(argv[i + 1]);
            } else if (argv[i][1] == 'i') {
                prompt = std::string(argv[i + 1]);
            } else if (argv[i][1] == 'z') {
                tokenizer_path = std::string(argv[i + 1]);
            } else if (argv[i][1] == 'm') {
                mode = std::string(argv[i + 1]);
            } else if (argv[i][1] == 'y') {
                system_prompt = std::string(argv[i + 1]);
            } else if (argv[i][1] == 'o') {
                export_dir = std::string(argv[i + 1]);
            } else if (argv[i][1] == 'f') {
                checkpoint_format = std::string(argv[i + 1]);
            } else {
                error_usage();
            }
        }
        if (checkpoint_format != "bin" && checkpoint_format != "hf") {
            std::cerr << "unknown checkpoint format: " << checkpoint_format << " (expected bin|hf)\n";
            error_usage();
        }
    }
};

int main(int argc, char **argv) {
    ConsoleArgs args;
    args.parse(argc, argv);

    llama2cpp::Llama2Config config;
    config.checkpoint_path = args.checkpoint_path;
    config.checkpoint_format = args.checkpoint_format;
    config.tokenizer_path = args.tokenizer_path;
    config.temperature = args.temperature;
    config.topp = args.topp;
    config.steps = args.steps;
    config.rng_seed = args.rng_seed;
    config.max_context = args.max_context;

    llama2cpp::Llama2 llama2(config);

    // run!
    int status = EXIT_SUCCESS;
    if (args.mode == "generate") {
        llama2.generate(args.prompt);
    } else if (args.mode == "chat") {
        llama2.chat(args.prompt, args.system_prompt);
    } else if (args.mode == "export") {
        if (args.export_dir.empty()) {
            std::cerr << "export mode requires -o <output_dir>\n";
            ConsoleArgs::error_usage();
            status = EXIT_FAILURE;
        } else {
            llama2cpp::exportHF(args.export_dir, llama2cpp::loadModel(args.checkpoint_path));
        }
    } else {
        std::cerr << "unknown mode: " << args.mode << std::endl;
        ConsoleArgs::error_usage();
        status = EXIT_FAILURE;
    }
    return status;
}