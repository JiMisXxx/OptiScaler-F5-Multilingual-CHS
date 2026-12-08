#pragma once
// Safe start for a set that runs code we cannot vouch for: a custom register set (edited kernels) and the engine sets
// (NVFP4, INT8, FP8). Plain code with the marker file as its only outside, so tests/nr_safe_start_smoke.cpp runs it.
//
// A marker line (set name, recipe hash) is written just BEFORE a create that will use edited kernels or the engine, and
// taken away again when that is no longer in doubt: after kSafeFrames frames of Neural Rendering with it, when Neural
// Rendering is turned off while the game is alive, or when the latched set is another one. A line that is still there
// at the next start belongs to a session that died (inside the create, or inside the 300 frames). One dead session
// does not hold a set back (a game closed by the player, a crash that had nothing to do with it); the line counts the
// sessions in a row that died, and from kHoldAfter of them that set, with that recipe, is not applied until the player
// says Try again or its recipe changes. A device removed while a set is on trial counts as kHoldAfter at once. There
// is no exit hook: a game that is closed normally inside its 300 frames counts as one dead session, which is why one
// is not enough.
//
// The marker holds up to kMaxLines lines, so two sets that each crashed are both remembered.

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace DlssNr::SafeStart
{
constexpr int kSafeFrames = 300;
constexpr size_t kMaxLines = 16;
constexpr int kHoldAfter = 2; // dead sessions in a row that hold a set back

struct Line
{
    std::string name, hash;
    int dead =
        1; // sessions in a row that started this set with this recipe and did not get through (this one included)
};

inline bool SameName(std::string_view a, std::string_view b)
{
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](char l, char r)
                      { return std::tolower((unsigned char) l) == std::tolower((unsigned char) r); });
}

class Marker
{
  public:
    explicit Marker(std::filesystem::path path) : _path(std::move(path)) {}

    // True when a dead session left this set with this recipe (read from the file once)
    bool Held(const std::string& name, const std::string& hash)
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        for (const Line& l : _lines)
            if (SameName(l.name, name) && l.hash == hash && !IsArmed(l) && l.dead >= kHoldAfter)
                return true;
        return false;
    }

    // Any line of this name (so the caller reads the recipe hash only when there is one to compare)
    bool HasName(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        return std::any_of(_lines.begin(), _lines.end(), [&](const Line& l) { return SameName(l.name, name); });
    }

    // The player says Try again for this set: every line of it goes
    void TryAgain(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        _lines.erase(
            std::remove_if(_lines.begin(), _lines.end(), [&](const Line& l) { return SameName(l.name, name); }),
            _lines.end());
        if (_armed && SameName(_armedLine.name, name))
            _armed = false;
        Write();
    }

    // Just before a create that will use edited kernels or the engine. The same identity already armed (or already
    // through its frames this time Neural Rendering is on) writes nothing again. `latched` is what the session is
    // latched to: anything else is not this session's business (a stale answer from an earlier create). `applied`
    // changes when the set of kernels that are really applied changes (some compiled kernels first, the rest later):
    // a run that was through its frames with fewer of them is on trial again.
    void Arm(const std::string& name, const std::string& hash, const std::string& latched, unsigned applied = 0)
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        if (name.empty() || !SameName(name, latched))
            return;
        if (_armed && SameName(_armedLine.name, name) && _armedLine.hash == hash)
            return;
        if (_done && SameName(_doneLine.name, name) && _doneLine.hash == hash && _doneApplied == applied)
            return;
        _done = false;
        _doneApplied = applied;
        if (_armed)
            Remove(_armedLine);
        // A line of this identity from an earlier session: that session died, this one is one more try
        int dead = 1;
        for (const Line& l : _lines)
            if (SameName(l.name, name) && l.hash == hash)
                dead = l.dead + 1;
        Remove({ name, hash });
        _armedLine = { name, hash, dead };
        _armedApplied = applied;
        _lost = false;
        _armed = true;
        _frames = 0;
        _lastFrame = ~0ull;
        if (_lines.size() >= kMaxLines)
            _lines.erase(_lines.begin());
        _lines.push_back(_armedLine);
        Write();
    }

    // Called wherever Neural Rendering is built or run, with the number of the frame (the same for every call of a
    // frame). `latched` is the set it is latched to, empty for Base.
    void NoteFrame(const std::string& latched, bool nrOn, unsigned long long frame)
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        if (!nrOn)
        {
            _done = false; // the next time it is turned on counts again
            Disarm();
            return;
        }
        if (!_armed || _lost)
            return;
        if (latched.empty() || !SameName(latched, _armedLine.name))
        {
            Disarm(); // another set, or Base: this one is no longer in use
            return;
        }
        if (frame == _lastFrame)
            return;
        _lastFrame = frame;
        if (++_frames >= kSafeFrames)
        {
            Remove(_armedLine);
            _doneLine = _armedLine;
            _doneApplied = _armedApplied;
            _done = true; // survived: nothing more to do until the switch or the set changes
            _armed = false;
            Write();
        }
    }

    // The graphics device was removed while a set is on trial: that counts as enough dead sessions at once, and this
    // session no longer takes the line away
    void DeviceLost()
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        if (!_armed || _lost)
            return;
        _lost = true;
        for (Line& l : _lines)
            if (SameName(l.name, _armedLine.name) && l.hash == _armedLine.hash)
                l.dead = std::max(l.dead, kHoldAfter);
        Write();
    }

    // A clean exit of the game, for a caller that has one (the game's exit is not observed today: see above)
    void CleanExit()
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        Disarm();
    }

    int FramesSeen() const { return _frames; }
    bool Armed() const { return _armed; }
    std::vector<Line> Lines()
    {
        std::lock_guard<std::mutex> lock(_m);
        Load();
        return _lines;
    }

  private:
    void Load()
    {
        if (_loaded)
            return;
        _loaded = true;
        std::ifstream in(_path, std::ios::binary);
        std::string line;
        while (in && std::getline(in, line) && _lines.size() < kMaxLines)
        {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                line.pop_back();
            const size_t tab = line.find('\t');
            if (tab == std::string::npos || tab == 0)
                continue;
            const size_t second = line.find('\t', tab + 1);
            int dead = 1;
            if (second != std::string::npos)
                dead = std::clamp(atoi(line.c_str() + second + 1), 1, 99);
            _lines.push_back({ line.substr(0, tab),
                               line.substr(tab + 1, second == std::string::npos ? std::string::npos : second - tab - 1),
                               dead });
        }
    }
    bool IsArmed(const Line& l) const
    {
        return _armed && SameName(l.name, _armedLine.name) && l.hash == _armedLine.hash;
    }
    void Remove(const Line& line)
    {
        _lines.erase(std::remove_if(_lines.begin(), _lines.end(),
                                    [&](const Line& l) { return SameName(l.name, line.name) && l.hash == line.hash; }),
                     _lines.end());
    }
    void Disarm()
    {
        if (!_armed)
            return;
        if (_lost)
        {
            _armed = false; // the line stays: this session ended in a device loss
            _frames = 0;
            return;
        }
        Remove(_armedLine);
        _armed = false;
        _frames = 0;
        Write();
    }
    void Write()
    {
        std::error_code ec;
        if (_lines.empty())
        {
            std::filesystem::remove(_path, ec);
            return;
        }
        std::filesystem::create_directories(_path.parent_path(), ec);
        std::ofstream out(_path, std::ios::binary | std::ios::trunc);
        for (const Line& l : _lines)
            out << l.name << '\t' << l.hash << '\t' << l.dead << '\n';
    }

    std::mutex _m;
    std::filesystem::path _path;
    std::vector<Line> _lines; // everything in the file (the armed line included)
    bool _loaded = false;
    bool _armed = false, _done = false, _lost = false;
    Line _armedLine, _doneLine;
    unsigned _armedApplied = 0, _doneApplied = 0;
    int _frames = 0;
    unsigned long long _lastFrame = ~0ull;
};
} // namespace DlssNr::SafeStart
