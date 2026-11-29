#pragma once

// The post-NR LUT stack, parsed and baked off the render thread (PR #370 take-over: an Adjustments slider being
// dragged, a .cube loaded or a stack re-baked never stalls a frame). The render thread keeps grading with the last good
// lattice while one worker thread runs the synchronous DlssNr_LutChainEnsure (DlssNr_LutChain.h) on a state of its own.
//
// Who owns what:
//  - The base DlssNr_LutChainState fields (baked, key, strength, description, inputs, endsIn, errors, wanted,
//    preparing) are what the render thread shows and uploads; only the render thread reads or writes them (its
//    layers[] / adjust stay empty).
//  - `_work` (the parsed files, the adjustments' lattice, the bake) belongs to the worker while it runs; the render
//    thread never touches it.
//  - Under `_mutex` only: `_pending` (the newest request), `_done` (the newest finished result), `_busy`, `_stop`,
//    `_exited`, `_pausedForTest`. Under the process-wide cache's own mutex only: the cache. The two are never held
//    together, and neither is held while parsing, baking or copying a lattice into the render thread's fields.
//
// Requests coalesce: at most one running and one pending, and a newer request replaces the pending one, so the
// positions a slider passed through while a bake ran are dropped. A finished result is shown even when a newer request
// is already queued (it is a state the player did ask for, newer than the one on screen, so a slider being dragged
// previews live instead of waiting for the drag to end); results are shown in request order and never one older than a
// clear. Each result carries the key of its own bake, and the GPU passes upload by that key, so a lattice is never
// uploaded under another bake's name.
//
// Shared results: every owner (the NR stage on D3D12 or Vulkan, each F5LUT upscaler-output step) has its own worker,
// but the last few finished results are kept process-wide by request. A new owner (a feature re-created on a resolution
// change, NR coming back after being off) or one that comes back after standing aside grades with the matching result
// from the first frame instead of waiting for its own bake, which still runs and checks the files. One that comes back
// with no match shows nothing until its bake lands, never the stack it graded before it stood aside.
//
// Lifetime: no thread exists until the stack first holds something; the worker sleeps on a condition variable and ends
// on its own after 2 s with nothing to do or once it has cleared an emptied stack. While a stack is in use it is not
// idle (the once-a-second file check wakes it), so it can be alive at any time: it holds a reference on this module
// for as long as it runs (taken before it starts, dropped by FreeLibraryAndExitThread as its last act), so the DLL
// cannot be unmapped under it by a FreeLibrary; the destructor joins it. While the DLL detaches (NoteProcessDetach,
// from DllMain) a join could wait on the loader lock, so a worker still running then is detached instead: that only
// happens on process exit (the module reference rules out an unload with a live worker), where the OS has stopped it
// already. A worker that cannot be started (std::thread throws) is replaced by baking on the render thread.

#include "DlssNr_LutChain.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

class DlssNr_LutChainAsync : public DlssNr_LutChainState
{
  public:
    DlssNr_LutChainAsync() = default;
    DlssNr_LutChainAsync(const DlssNr_LutChainAsync&) = delete;
    DlssNr_LutChainAsync& operator=(const DlssNr_LutChainAsync&) = delete;

    ~DlssNr_LutChainAsync() { StopWorker(); }

    // DllMain, DLL_PROCESS_DETACH: from here on no worker is joined (see Lifetime above).
    static void NoteProcessDetach() { Detaching().store(true); }

    // Render thread, every frame the stack is used (an empty `entries` clears it). Hands the request to the worker when
    // it differs from the last one (and about once a second, so a .cube re-exported in place is picked up), takes in a
    // finished result, and returns whether a lattice can be graded with now: the last good one while a new one is
    // made, none before the first is ready (`preparing` says one is on its way).
    bool Ensure(const std::vector<DlssNr::ChainEntry>& entries,
                DlssNr::FrameDecode frameDecode = DlssNr::FrameDecode::Srgb)
    {
        const auto now = std::chrono::steady_clock::now();
        const bool resumed = _everEnsured && now - _lastEnsure > kResumeGap;
        _lastEnsure = now;
        _everEnsured = true;

        TakeResult();

        const bool want =
            std::any_of(entries.begin(), entries.end(), [](const DlssNr::ChainEntry& e)
                        { return e.adjustments ? !DlssNr::IsNeutralCustomLut(e.adjust) : !e.path.empty(); });
        if (!want)
        {
            if (_requestedSomething)
            {
                // Shown at once: nothing is graded from this frame on, and no result asked for before is shown.
                ClearShown();
                _floorSeq = _seq + 1;
                if (WorkerRunning())
                    Submit({}, frameDecode, false, true); // the worker lets go of the parsed files, then exits
                _requested.clear();
                _requestedSomething = false;
            }
            preparing = false;
            return false;
        }

        const bool timeCheck = --_untilTimeCheck <= 0;
        if (timeCheck)
            _untilTimeCheck = kTimeCheckEvery;

        const bool changed =
            !_requestedSomething || frameDecode != _requestedDecode || !SameEntries(entries, _requested);
        if (changed || timeCheck)
        {
            const std::string signature = Signature(entries, frameDecode);
            if (changed && (!Loaded() || resumed))
            {
                // A fresh owner, or one back from standing aside with another stack asked for: another owner's result
                // for this request, else nothing until this one's own bake lands (never the stack from before).
                std::shared_ptr<const Result> shared = SharedFind(signature);
                if (shared != nullptr)
                    Show(*shared, true);
                else if (Loaded())
                {
                    ClearShown();
                    _floorSeq = _seq + 1;
                }
            }
            // a fresh owner's first request also looks at the files' times: a shared result may be older than them
            Submit(entries, frameDecode, timeCheck || !_requestedSomething, changed, signature);
            if (changed)
                _awaitingSeq = _seq;
            _requested = entries;
            _requestedDecode = frameDecode;
            _requestedSomething = true;
        }

        wanted = true;
        preparing = !Loaded() && shownSeq < _awaitingSeq;
        // A lattice of light was made for a Linear HDR frame: on any other it would read as display values, so it waits
        // for the bake made for this frame (a frame changing decode, for as long as that bake takes).
        if (baked.outputsLight && frameDecode != DlssNr::FrameDecode::LinearHdr)
            return false;
        return Loaded();
    }

    // The request the shown result was made for (0 before the first); only ever grows.
    uint64_t shownSeq = 0;
    // The newest request handed to the worker.
    uint64_t RequestedSeq() const { return _seq; }

    // Tests: waits until the worker has nothing left to do (it is not paused), then takes in its result.
    void WaitIdleForTest()
    {
        WaitIdleNoTakeForTest();
        TakeResult();
    }
    void WaitIdleNoTakeForTest()
    {
        for (;;)
        {
            {
                std::lock_guard lock(_mutex);
                if (!_busy && !_pending.has_value())
                    break;
            }
            std::this_thread::yield();
        }
    }
    // Tests: holds the worker before its next request, so the order of what is queued is exact.
    void PauseWorkerForTest(bool paused)
    {
        {
            std::lock_guard lock(_mutex);
            _pausedForTest = paused;
        }
        _wake.notify_one();
    }
    // Tests: hands a request to the worker without taking in a result first (Ensure always takes one first).
    void SubmitNoTakeForTest(const std::vector<DlssNr::ChainEntry>& entries, DlssNr::FrameDecode frameDecode)
    {
        Submit(entries, frameDecode, false, true, Signature(entries, frameDecode));
        _awaitingSeq = _seq;
        _requested = entries;
        _requestedDecode = frameDecode;
        _requestedSomething = true;
    }
    // Tests: whether a worker thread is alive.
    bool WorkerAliveForTest() { return WorkerRunning(); }
    // Tests: forgets the process-wide shared results.
    static void ClearSharedForTest()
    {
        std::lock_guard lock(SharedMutex());
        Shared().clear();
    }

  private:
    static constexpr int kTimeCheckEvery = 60; // as DlssNr_LutChainEnsure's own file-time check
    static constexpr auto kIdleExit = std::chrono::seconds(2);
    static constexpr auto kResumeGap = std::chrono::milliseconds(250); // no Ensure for this long: stood aside
    static constexpr size_t kSharedResults = 4;

    struct Request
    {
        std::vector<DlssNr::ChainEntry> entries;
        DlssNr::FrameDecode decode = DlssNr::FrameDecode::Srgb;
        bool timeCheck = false; // look at the files' write times
        bool publish = false;   // hand back a result even if nothing changed (a request the render thread waits on)
        uint64_t seq = 0;
        std::string signature; // for the process-wide shared results
    };

    // What the render thread shows, made by the worker. The lattice is shared between the results of one bake and the
    // process-wide results (made once per bake); the render thread copies it only when the key it shows changes.
    struct Result
    {
        uint64_t seq = 0;
        std::shared_ptr<const DlssNr::Lut3D> baked;
        std::string key;
        std::string bakedOn;
        float strength = 1.0f;
        DlssNr::LayerInput inputs[DlssNr::kMaxLutChainLayers] {};
        DlssNr::LutSpace endsIn = DlssNr::LutSpace::Display;
        DlssNr::FrameDecode decode = DlssNr::FrameDecode::Srgb;
        std::string description;
        int failedLayer = -1;
        std::string failedPath;
        std::string error;
    };

    struct SharedResult
    {
        std::string signature;
        std::shared_ptr<const Result> result; // always with its lattice
    };

    // A reference on the module this code lives in, held by a running worker (Lifetime above). Null off Windows.
    static void* PinModule()
    {
#ifdef _WIN32
        HMODULE module = nullptr;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&PinModule), &module))
            return module;
#endif
        return nullptr;
    }
    static void UnpinModule(void* pin)
    {
#ifdef _WIN32
        if (pin != nullptr)
            FreeLibrary(static_cast<HMODULE>(pin));
#else
        (void) pin;
#endif
    }
    // The worker's last act: drops its reference and ends the thread without returning into this module.
    static void UnpinModuleAndExit(void* pin)
    {
#ifdef _WIN32
        if (pin != nullptr)
            FreeLibraryAndExitThread(static_cast<HMODULE>(pin), 0);
#else
        (void) pin;
#endif
    }

    static std::atomic<bool>& Detaching()
    {
        static std::atomic<bool> detaching { false };
        return detaching;
    }
    static std::mutex& SharedMutex()
    {
        static std::mutex m;
        return m;
    }
    static std::vector<SharedResult>& Shared()
    {
        static std::vector<SharedResult> results;
        return results;
    }

    static std::shared_ptr<const Result> SharedFind(const std::string& signature)
    {
        std::lock_guard lock(SharedMutex());
        for (const SharedResult& s : Shared())
            if (s.signature == signature)
                return s.result;
        return nullptr;
    }

    static void SharedPut(const std::string& signature, std::shared_ptr<const Result> result)
    {
        std::shared_ptr<const Result> dropped; // freed after the lock
        std::lock_guard lock(SharedMutex());
        auto& results = Shared();
        for (auto it = results.begin(); it != results.end(); ++it)
            if (it->signature == signature)
            {
                dropped = std::move(it->result);
                results.erase(it);
                break;
            }
        results.insert(results.begin(), { signature, std::move(result) });
        if (results.size() > kSharedResults)
        {
            if (dropped == nullptr)
                dropped = std::move(results.back().result);
            results.pop_back();
        }
    }

    // NaN reads as 0, as the adjustments read it (ClampCustomLut), so it never looks like a change every frame.
    static float Num(float v) { return std::isnan(v) ? 0.0f : v; }

    static bool SameEntry(const DlssNr::ChainEntry& a, const DlssNr::ChainEntry& b)
    {
        const DlssNr::CustomLutParams &p = a.adjust, &q = b.adjust;
        return a.path == b.path && Num(a.strength) == Num(b.strength) && a.input == b.input &&
               a.adjustments == b.adjustments && Num(p.exposure) == Num(q.exposure) &&
               Num(p.brightness) == Num(q.brightness) && Num(p.gamma) == Num(q.gamma) &&
               Num(p.blacks) == Num(q.blacks) && Num(p.whites) == Num(q.whites) && Num(p.contrast) == Num(q.contrast) &&
               Num(p.temperature) == Num(q.temperature) && Num(p.saturation) == Num(q.saturation);
    }

    static bool SameEntries(const std::vector<DlssNr::ChainEntry>& a, const std::vector<DlssNr::ChainEntry>& b)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (!SameEntry(a[i], b[i]))
                return false;
        return true;
    }

    // The request as text, for the shared results (made only when a request is handed over, not every frame).
    static std::string Signature(const std::vector<DlssNr::ChainEntry>& entries, DlssNr::FrameDecode frameDecode)
    {
        std::string s = "d" + std::to_string((int) frameDecode);
        for (const DlssNr::ChainEntry& e : entries)
        {
            s += "\n" + e.path + "|" + std::to_string(Num(e.strength)) + "|" + std::to_string(e.input);
            if (e.adjustments)
                s += "|" + DlssNr::CustomLutKey(e.adjust, frameDecode);
        }
        return s;
    }

    void ClearShown()
    {
        wanted = false;
        preparing = false;
        key.clear();
        bakedOn.clear();
        baked = DlssNr::Lut3D();
        strength = 1.0f;
        for (DlssNr::LayerInput& in : inputs)
            in = DlssNr::LayerInput();
        endsIn = DlssNr::LutSpace::Display;
        description.clear();
        failedLayer = -1;
        failedPath.clear();
        error.clear();
    }

    // Into the render thread's fields; the lattice (shared, so copied) only when `withLattice`.
    void Show(const Result& r, bool withLattice)
    {
        if (withLattice && r.baked != nullptr)
            baked = *r.baked;
        key = r.key;
        bakedOn = r.bakedOn;
        strength = r.strength;
        std::copy(std::begin(r.inputs), std::end(r.inputs), inputs);
        endsIn = r.endsIn;
        decode = r.decode;
        description = r.description;
        failedLayer = r.failedLayer;
        failedPath = r.failedPath;
        error = r.error;
    }

    bool WorkerRunning()
    {
        std::lock_guard lock(_mutex);
        return _thread.joinable() && !_exited;
    }

    void Submit(const std::vector<DlssNr::ChainEntry>& entries, DlssNr::FrameDecode frameDecode, bool timeCheck,
                bool publish, std::string signature = {})
    {
        Request r;
        r.entries = entries;
        r.decode = frameDecode;
        r.signature = std::move(signature);
        r.seq = ++_seq;

        if (_noThread)
        {
            // No worker could be started: bake here, as before the worker existed.
            r.timeCheck = timeCheck;
            r.publish = publish;
            std::unique_ptr<Result> result = Run(r);
            if (result != nullptr)
            {
                std::lock_guard lock(_mutex);
                _done = std::move(result);
            }
            TakeResult();
            return;
        }

        bool start = false;
        {
            std::lock_guard lock(_mutex);
            // a pending request it replaces may have asked for these: keep them
            const bool had = _pending.has_value();
            r.timeCheck = timeCheck || (had && _pending->timeCheck);
            r.publish = publish || (had && _pending->publish);
            _pending = std::move(r);
            start = !_thread.joinable() || _exited;
        }
        if (start)
        {
            if (_thread.joinable())
                _thread.join(); // it ended on its own
            {
                std::lock_guard lock(_mutex);
                _exited = false;
                _stop = false;
            }
            void* pin = PinModule();
            try
            {
                _thread = std::thread(
                    [this, pin]
                    {
                        WorkerLoop();
                        // nothing of this object or module is touched after this: the module may unload right here
                        UnpinModuleAndExit(pin);
                    });
            }
            catch (const std::system_error&)
            {
                UnpinModule(pin);
                _noThread = true;
                std::optional<Request> queued;
                {
                    std::lock_guard lock(_mutex);
                    queued = std::move(_pending);
                    _pending.reset();
                }
                if (queued.has_value())
                {
                    std::unique_ptr<Result> result = Run(*queued);
                    if (result != nullptr)
                    {
                        std::lock_guard lock(_mutex);
                        _done = std::move(result);
                    }
                    TakeResult();
                }
                return;
            }
        }
        _wake.notify_one();
    }

    void TakeResult()
    {
        std::unique_ptr<Result> r;
        {
            std::lock_guard lock(_mutex);
            r = std::move(_done);
        }
        if (r == nullptr || r->seq < _floorSeq || r->seq <= shownSeq)
            return; // nothing new, or asked for before the stack was cleared

        shownSeq = r->seq;
        // a key names its bake: the same key is the same lattice, already here unless the shown one was cleared
        Show(*r, r->key != key || !Loaded());
    }

    // The synchronous bake for one request, on the worker (or the render thread without one). Null when there is
    // nothing new to hand back.
    std::unique_ptr<Result> Run(const Request& r)
    {
        // The synchronous Ensure looks at write times when its countdown runs out: run it out only when asked.
        _work.ensuresUntilTimeCheck = r.timeCheck ? 0 : 1 << 20;
        const std::string before = _work.key;
        const std::string beforeError = _work.error;
        DlssNr_LutChainEnsure(&_work, r.entries, r.decode);

        const bool changed = _work.key != before || _work.error != beforeError;
        if (!r.publish && !changed)
            return nullptr;

        auto result = std::make_unique<Result>();
        result->seq = r.seq;
        if (_work.key != _publishedKey || _publishedLattice == nullptr)
            _publishedLattice = std::make_shared<const DlssNr::Lut3D>(_work.baked);
        result->baked = _publishedLattice;
        _publishedKey = _work.key;
        result->key = _work.key;
        result->bakedOn = _work.bakedOn;
        result->strength = _work.strength;
        std::copy(std::begin(_work.inputs), std::end(_work.inputs), result->inputs);
        result->endsIn = _work.endsIn;
        result->decode = _work.decode;
        result->description = _work.description;
        result->failedLayer = _work.failedLayer;
        result->failedPath = _work.failedPath;
        result->error = _work.error;

        if (!r.signature.empty() && _work.Loaded())
            SharedPut(r.signature, std::make_shared<const Result>(*result));
        return result;
    }

    void WorkerLoop()
    {
        for (;;)
        {
            Request r;
            {
                std::unique_lock lock(_mutex);
                const bool woken =
                    _wake.wait_for(lock, kIdleExit, [&] { return _stop || (_pending.has_value() && !_pausedForTest); });
                if (_stop)
                    return;
                if (!woken)
                {
                    if (_pausedForTest)
                        continue;
                    // Idle: end, so a worker is rarely alive when the DLL detaches. Started again on the next request.
                    _exited = true;
                    return;
                }
                r = std::move(*_pending);
                _pending.reset();
                _busy = true;
            }

            std::unique_ptr<Result> result = Run(r);

            std::unique_ptr<Result> replaced; // a result never taken in: freed after the lock
            std::lock_guard lock(_mutex);
            if (result != nullptr)
            {
                replaced = std::move(_done);
                _done = std::move(result);
            }
            _busy = false;
            // An emptied stack: its files are let go above; with nothing queued the thread ends (started again on use).
            if (r.entries.empty() && !_pending.has_value())
            {
                _exited = true;
                return;
            }
        }
    }

    void StopWorker()
    {
        if (Detaching().load())
        {
            // The loader lock may be held, and on process exit the worker is already gone (possibly holding _mutex):
            // neither lock nor join. A worker still running is let go.
            if (_thread.joinable())
                _thread.detach();
            return;
        }
        {
            std::lock_guard lock(_mutex);
            _stop = true;
            _pending.reset();
        }
        _wake.notify_one();
        if (_thread.joinable())
            _thread.join();
    }

    // Render thread only.
    std::vector<DlssNr::ChainEntry> _requested; // the entries last handed to the worker
    DlssNr::FrameDecode _requestedDecode = DlssNr::FrameDecode::Srgb;
    bool _requestedSomething = false;
    int _untilTimeCheck = kTimeCheckEvery;
    uint64_t _floorSeq = 0;    // results asked for before this request are not shown (the stack was cleared since)
    uint64_t _seq = 0;         // the newest request's number (written here, read by the worker through Request)
    uint64_t _awaitingSeq = 0; // the newest request that changed the stack: `preparing` until a result reaches it
    bool _everEnsured = false;
    std::chrono::steady_clock::time_point _lastEnsure {};
    bool _noThread = false; // std::thread could not be started: bake on the render thread
    std::thread _thread;    // started, joined and restarted here; `_exited` says when it ended on its own

    // Worker only, while it runs (the render thread when there is no worker).
    DlssNr_LutChainState _work;
    std::string _publishedKey;
    std::shared_ptr<const DlssNr::Lut3D> _publishedLattice;

    // Under _mutex.
    std::mutex _mutex;
    std::condition_variable _wake;
    std::optional<Request> _pending;
    std::unique_ptr<Result> _done;
    bool _busy = false;
    bool _stop = false;
    bool _exited = false; // the worker ended on its own; joined before the next start
    bool _pausedForTest = false;
};
