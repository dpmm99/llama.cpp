#pragma once

#include "llama.h"

#include <string>
#include <vector>
#include <memory>

//
// Custom sampling extension ABI
//
// An extension is a dynamically loaded shared library (DLL/SO) that exports
// the following C functions.  The server loads one instance per slot so that
// each slot maintains independent extension state.
//
// Extension function signatures (all extern "C"):
//
//   const char * llama_sampling_ext_api_version();
//       Return "1".  The server checks this first; mismatch aborts load.
//
//   void * llama_sampling_ext_init(int slot_id, const char * params, const struct llama_vocab * vocab);
//       Called once when a slot is about to start generating.
//       - slot_id : unique slot identifier
//       - params  : optional null-terminated init string (may be NULL)
//       - vocab   : llama vocabulary (for tokenization, etc.; may be NULL)
//       Returns an opaque handle used for all subsequent calls.
//
//   bool llama_sampling_ext_pre_sample(void * handle,
//                                      llama_token_data_array * candidates);
//       Called BEFORE the sampler chain runs.  The extension may inspect or
//       modify the candidate array (logits, filtering, etc.).
//       Return true  -> proceed with normal sampling
//       Return false -> skip sampler chain; the extension must set
//                       candidates->selected to the desired token index
//                       and candidates->sorted = false.
//
//   void llama_sampling_ext_post_sample(void * handle,
//                                       llama_token sampled,
//                                       llama_token * override,
//                                       const llama_token * history,
//                                       size_t history_size);
//       Called AFTER sampling, before the token is accepted.
//       - sampled    : token chosen by the sampler chain
//       - override   : set to a valid token id to replace `sampled`,
//                      or leave unchanged (no guarantee on initial value)
//       - history    : recent token history (most recent last)
//       - history_size : number of entries in history
//
//   void llama_sampling_ext_free(void * handle);
//       Called when the slot is released or the server shuts down.
//

// Expected API version string
#define LLAMA_SAMPLING_EXT_API_VERSION "1"

// Function pointer types matching the extension ABI
typedef const char * (*llama_sampling_ext_api_version_fn)();
typedef void *       (*llama_sampling_ext_init_fn)(int, const char *, const struct llama_vocab *);
typedef bool         (*llama_sampling_ext_pre_sample_fn)(void *, llama_token_data_array *);
typedef void         (*llama_sampling_ext_post_sample_fn)(void *, llama_token, llama_token *, const llama_token *, size_t);
typedef void         (*llama_sampling_ext_free_fn)(void *);

//
// Loader: loads a shared library, resolves symbols, and manages per-slot
// extension instances.
//

struct common_sampling_ext;

// Try to load the extension at the given path.
// Returns a non-null shared pointer on success, or nullptr on failure
// (with error logged to stderr).
std::shared_ptr<common_sampling_ext> common_sampling_ext_load(const std::string & path);

// Initialize a per-slot extension instance.
// Returns an opaque per-slot handle, or nullptr on failure.
void * common_sampling_ext_init_slot(common_sampling_ext * ext, int slot_id, const char * params, const struct llama_vocab * vocab);

// Call the extension's pre_sample callback.
// Returns true to proceed with normal sampling, false to use the extension's
// selected token from the candidates array.
bool common_sampling_ext_pre_sample(common_sampling_ext * ext, void * slot_handle, llama_token_data_array * candidates);

// Call the extension's post_sample callback.
// If the extension wants to override the token, *override will be set to a
// valid token id.  Callers should initialize *override to LLAMA_TOKEN_NULL
// before calling.
void common_sampling_ext_post_sample(common_sampling_ext * ext, void * slot_handle,
                                     llama_token sampled, llama_token * override,
                                     const llama_token * history, size_t history_size);

// Free a per-slot extension instance.
void common_sampling_ext_free_slot(common_sampling_ext * ext, void * slot_handle);

// Get the load error message (if load failed).
const char * common_sampling_ext_error();
