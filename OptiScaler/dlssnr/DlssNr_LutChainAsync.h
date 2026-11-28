#pragma once

// The post-NR LUT stack, parsed and baked off the render thread (PR #370 take-over: an Adjustments slider being
// dragged, a .cube loaded or a stack re-baked never stalls a frame). The render thread keeps grading with the last good
// lattice while one worker thread runs the synchronous DlssNr_LutChainEnsure (DlssNr_LutChain.h) on a state of its own.
//
// Who owns what:
//  - The base DlssNr_LutChainState fields (baked, key, strength, description, inputs, endsIn, errors, wanted) are what
//    the render thread shows and uploads; only the render thread reads or writes them (its layers[] / adjust stay
//    empty).
//  - `_work` (the parsed files, the adjustments' lattice, the bake) belongs to the worker while it runs; the render
//    thread never touches it.
//  - Under `_mutex` only: `_pending` (the newest request), `_done` (the newest finished result), `_busy`, `_stop`.
//    One lock, never held while parsing, baking or copying a lattice into the render thread's fields, and never taken
//    together with another lock.
//
// Requests coalesce: at most one running and one pending, and a newer request replaces the pending one, so the
// positions a slider passed through while a bake ran are dropped. A finished result is shown even when a newer request
// is already queued (it is a state the player did ask for, newer than the one on screen, so a slider being dragged
// previews live instead of waiting for the drag to end); results are shown in request order and never one older than a
// clear. Each result carries the key of its own bake, and the GPU passes upload by that key, so a lattice is never
// uploaded under another bake's name.
//
// Lifetime: no thread exists until the stack first holds something; the worker sleeps on a condition variable, exits
// on its own once it has cleared an emptied stack, and is joined by the destructor (no detached thread).

#include "DlssNr_LutChain.h"

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

class DlssNr_LutChainAsync : public DlssNr_LutChainState
{
  public:
    DlssNr_LutChainAsync() = default;
    DlssNr_LutChainAsync(const DlssNr_LutChainAsync&) = delete;
    DlssNr_LutChainAsync& operator=(const DlssNr_LutChainAsync&) = delete;

    ~DlssNr_LutChainAsync() { StopWorker(); }

    // Render thread, every frame the stack is used (an empty `entries` clears it). Hands the request to the worker when
    // it differs from the last one (and about once a second, so a .cube re-exported in place is picked up), takes in a
    // finished result, and returns whether a lattice can be graded with now: the last good one while a new one is
    // made, none before the first is ready (`preparing` says one is on its way).
    bool Ensure(const std::vector<DlssNr::ChainEntry>& entries,
                DlssNr::FrameDecode frameDecode = DlssNr::FrameDecode::Srgb)
    {
        TakeResult();

        const bool want =
            std::any_of(entries.begin(), entries.end(), [](const DlssNr::ChainEntry& e)
                        { return e.adjustments ? !DlssNr::IsNeutralCustomLut(e.adjust) : !e.path.empty(); });
        if (!want)
        {
            if (!_requested.empty() || _requestedSomething)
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
            Submit(entries, frameDecode, timeCheck, changed);
            _requested = entries;
            _requestedDecode = frameDecode;
            _requestedSomething = true;
        }

        wanted = true;
        {
            std::lock_guard lock(_mutex);
            preparing = !Loaded() && (_busy || _pending.has_value() || _done != nullptr);
        }
        return Loaded();
    }

    // Tests: waits until the worker has nothing left to do, then takes in its result.
    void WaitIdleForTest()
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
        TakeResult();
    }

    // The request the shown result was made for (0 before the first); only ever grows.
    uint64_t shownSeq = 0;
    // The newest request handed to the worker.
    uint64_t RequestedSeq() const { return _seq; }

  private:
    static constexpr int kTimeCheckEvery = 60; // as DlssNr_LutChainEnsure's own file-time check

    struct Request
    {
        std::vector<DlssNr::ChainEntry> entries;
        DlssNr::FrameDecode decode = DlssNr::FrameDecode::Srgb;
        bool timeCheck = false; // look at the files' write times
        bool publish = false;   // hand back a result even if nothing changed (a request the render thread waits on)
        bool needBaked = false; // the render thread holds no lattice: hand it one even if the bake is the last one
        uint64_t seq = 0;
    };

    // What the render thread shows, made by the worker. The lattice only when its bake differs from the last one handed
    // back (a single layer's strength changes nothing in it).
    struct Result
    {
        uint64_t seq = 0;
        bool hasBaked = false;
        DlssNr::Lut3D baked;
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

    static bool SameEntry(const DlssNr::ChainEntry& a, const DlssNr::ChainEntry& b)
    {
        const DlssNr::CustomLutParams &p = a.adjust, &q = b.adjust;
        return a.path == b.path && a.strength == b.strength && a.input == b.input && a.adjustments == b.adjustments &&
               p.exposure == q.exposure && p.brightness == q.brightness && p.gamma == q.gamma && p.blacks == q.blacks &&
               p.whites == q.whites && p.contrast == q.contrast && p.temperature == q.temperature &&
               p.saturation == q.saturation;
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

    bool WorkerRunning()
    {
        std::lock_guard lock(_mutex);
        return _thread.joinable() && !_exited;
    }

    void Submit(const std::vector<DlssNr::ChainEntry>& entries, DlssNr::FrameDecode frameDecode, bool timeCheck,
                bool publish)
    {
        bool start = false;
        {
            std::lock_guard lock(_mutex);
            Request r;
            r.entries = entries;
            r.decode = frameDecode;
            r.seq = ++_seq;
            // a pending request it replaces may have asked for these: keep them
            const bool had = _pending.has_value();
            r.timeCheck = timeCheck || (had && _pending->timeCheck);
            r.publish = publish || (had && _pending->publish);
            r.needBaked = !Loaded() || (had && _pending->needBaked);
            _pending = std::move(r);
            start = !_thread.joinable() || _exited;
        }
        if (start)
        {
            if (_thread.joinable())
                _thread.join(); // it exited on its own after a clear
            _exited = false;
            _thread = std::thread([this] { WorkerLoop(); });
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
        if (r->hasBaked)
            baked = std::move(r->baked);
        key = std::move(r->key);
        bakedOn = std::move(r->bakedOn);
        strength = r->strength;
        std::copy(std::begin(r->inputs), std::end(r->inputs), inputs);
        endsIn = r->endsIn;
        decode = r->decode;
        description = std::move(r->description);
        failedLayer = r->failedLayer;
        failedPath = std::move(r->failedPath);
        error = std::move(r->error);
    }

    void WorkerLoop()
    {
        std::string publishedKey;
        for (;;)
        {
            Request r;
            {
                std::unique_lock lock(_mutex);
                _wake.wait(lock, [&] { return _stop || _pending.has_value(); });
                if (_stop)
                    return;
                r = std::move(*_pending);
                _pending.reset();
                _busy = true;
            }

            // The synchronous Ensure looks at write times when its countdown runs out: run it out only when asked.
            _work.ensuresUntilTimeCheck = r.timeCheck ? 0 : 1 << 20;
            const std::string before = _work.key;
            const std::string beforeError = _work.error;
            DlssNr_LutChainEnsure(&_work, r.entries, r.decode);

            std::unique_ptr<Result> result;
            const bool changed = _work.key != before || _work.error != beforeError;
            if (r.publish || changed)
            {
                result = std::make_unique<Result>();
                result->seq = r.seq;
                result->hasBaked = _work.key != publishedKey || r.needBaked;
                if (result->hasBaked)
                    result->baked = _work.baked;
                publishedKey = _work.key;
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
            }

            std::lock_guard lock(_mutex);
            if (result != nullptr)
            {
                // A result not yet taken holds the lattice this one leaves out (the same bake): carry it over.
                if (_done != nullptr && _done->hasBaked && !result->hasBaked)
                {
                    result->baked = std::move(_done->baked);
                    result->hasBaked = true;
                }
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
    uint64_t _floorSeq = 0; // results asked for before this request are not shown (the stack was cleared since)
    uint64_t _seq = 0;      // the newest request's number (written here, read by the worker through Request)
    std::thread _thread;    // started, joined and restarted here; `_exited` says when it ended on its own

    // Worker only, while it runs.
    DlssNr_LutChainState _work;

    // Under _mutex.
    std::mutex _mutex;
    std::condition_variable _wake;
    std::optional<Request> _pending;
    std::unique_ptr<Result> _done;
    bool _busy = false;
    bool _stop = false;
    bool _exited = false; // the worker ended on its own after a clear; joined before the next start
};
