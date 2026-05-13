#include "sampling-ext.h"

#include <cstdlib>
#include <cstring>

//
// Cross-platform dynamic library loader
//

#ifdef _WIN32
#   define WIN32_LEAN_AND_MEAN
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#else
#   include <dlfcn.h>
#endif

// Opaque handle type - always void*, works on all platforms
using dl_handle_ptr = void *;

static std::string g_sampling_ext_error;

static dl_handle_ptr ext_load_library(const std::string & path) {
#ifdef _WIN32
    HMODULE h = LoadLibraryA(path.c_str());
    if (!h) {
        LPSTR buf = nullptr;
        DWORD code = GetLastError();
        if (FormatMessageA(
                FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                (LPSTR)&buf, 0, nullptr)) {
            g_sampling_ext_error = std::string(buf);
            LocalFree(buf);
        } else {
            g_sampling_ext_error = "LoadLibraryA failed with code " + std::to_string(code);
        }
    }
    return reinterpret_cast<dl_handle_ptr>(h);
#else
    void * h = dlopen(path.c_str(), RTLD_NOW);
    if (!h) {
        g_sampling_ext_error = dlerror();
    }
    return h;
#endif
}

static void ext_free_library(dl_handle_ptr h) {
    if (!h) return;
#ifdef _WIN32
    FreeLibrary(reinterpret_cast<HMODULE>(h));
#else
    dlclose(h);
#endif
}

static void * ext_get_symbol(dl_handle_ptr h, const char * name) {
    if (!h || !name) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void *>(GetProcAddress(reinterpret_cast<HMODULE>(h), name));
#else
    return dlsym(h, name);
#endif
}

//
// common_sampling_ext implementation
//

struct common_sampling_ext {
    dl_handle_ptr handle = nullptr;

    llama_sampling_ext_api_version_fn  fn_api_version  = nullptr;
    llama_sampling_ext_init_fn         fn_init         = nullptr;
    llama_sampling_ext_pre_sample_fn   fn_pre_sample   = nullptr;
    llama_sampling_ext_post_sample_fn  fn_post_sample  = nullptr;
    llama_sampling_ext_free_fn         fn_free         = nullptr;
};

namespace {
    struct sampling_ext_deleter {
        void operator()(common_sampling_ext * ext) const {
            if (ext && ext->handle) {
                ext_free_library(ext->handle);
            }
            delete ext;
        }
    };
}

std::shared_ptr<common_sampling_ext> common_sampling_ext_load(const std::string & path) {
    g_sampling_ext_error.clear();

    if (path.empty()) {
        return nullptr;
    }

    dl_handle_ptr h = ext_load_library(path);
    if (!h) {
        return nullptr;
    }

    auto * raw = new common_sampling_ext();
    raw->handle = h;

    raw->fn_api_version = reinterpret_cast<llama_sampling_ext_api_version_fn>(
        ext_get_symbol(h, "llama_sampling_ext_api_version"));
    if (!raw->fn_api_version) {
        g_sampling_ext_error = "Symbol not found: llama_sampling_ext_api_version";
        ext_free_library(h);
        delete raw;
        return nullptr;
    }

    const char * ver = raw->fn_api_version();
    if (!ver || std::strcmp(ver, LLAMA_SAMPLING_EXT_API_VERSION) != 0) {
        g_sampling_ext_error = "Extension API version mismatch: expected '" +
                               std::string(LLAMA_SAMPLING_EXT_API_VERSION) + "', got '" +
                               std::string(ver ? ver : "(null)") + "'";
        ext_free_library(h);
        delete raw;
        return nullptr;
    }

    raw->fn_init = reinterpret_cast<llama_sampling_ext_init_fn>(
        ext_get_symbol(h, "llama_sampling_ext_init"));
    raw->fn_pre_sample = reinterpret_cast<llama_sampling_ext_pre_sample_fn>(
        ext_get_symbol(h, "llama_sampling_ext_pre_sample"));
    raw->fn_post_sample = reinterpret_cast<llama_sampling_ext_post_sample_fn>(
        ext_get_symbol(h, "llama_sampling_ext_post_sample"));
    raw->fn_free = reinterpret_cast<llama_sampling_ext_free_fn>(
        ext_get_symbol(h, "llama_sampling_ext_free"));

    if (!raw->fn_init || !raw->fn_pre_sample || !raw->fn_post_sample || !raw->fn_free) {
        std::string missing;
        if (!raw->fn_init) missing += "llama_sampling_ext_init ";
        if (!raw->fn_pre_sample) missing += "llama_sampling_ext_pre_sample ";
        if (!raw->fn_post_sample) missing += "llama_sampling_ext_post_sample ";
        if (!raw->fn_free) missing += "llama_sampling_ext_free ";
        g_sampling_ext_error = "Missing symbols: " + missing;
        ext_free_library(h);
        delete raw;
        return nullptr;
    }

    return std::shared_ptr<common_sampling_ext>(raw, sampling_ext_deleter());
}

void * common_sampling_ext_init_slot(common_sampling_ext * ext, int slot_id, const char * params, const struct llama_vocab * vocab) {
    if (!ext || !ext->fn_init) return nullptr;
    return ext->fn_init(slot_id, params, vocab);
}

bool common_sampling_ext_pre_sample(common_sampling_ext * ext, void * slot_handle, llama_token_data_array * candidates) {
    if (!ext || !ext->fn_pre_sample || !slot_handle) return true;
    return ext->fn_pre_sample(slot_handle, candidates);
}

void common_sampling_ext_post_sample(common_sampling_ext * ext, void * slot_handle,
                                     llama_token sampled, llama_token * override,
                                     const llama_token * history, size_t history_size) {
    if (!ext || !ext->fn_post_sample || !slot_handle) return;
    ext->fn_post_sample(slot_handle, sampled, override, history, history_size);
}

void common_sampling_ext_free_slot(common_sampling_ext * ext, void * slot_handle) {
    if (!ext || !ext->fn_free || !slot_handle) return;
    ext->fn_free(slot_handle);
}

const char * common_sampling_ext_error() {
    return g_sampling_ext_error.c_str();
}
