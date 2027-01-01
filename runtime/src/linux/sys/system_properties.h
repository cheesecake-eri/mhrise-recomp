#pragma once
// The two system properties libnnsdk reads: the language, from the locale ("es_ES.UTF-8" as "es-ES"), and the time zone.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

constexpr size_t PROP_VALUE_MAX = 92;

inline std::string system_locale() {
    std::string locale;
    for (const char* variable : {"LC_ALL", "LC_MESSAGES", "LANG"})
        if (const char* v = getenv(variable); v && *v) {
            locale = v;
            break;
        }
    locale.resize(std::min({locale.find('.'), locale.find('@'), locale.size()}));
    std::replace(locale.begin(), locale.end(), '_', '-');
    return locale;
}

// /etc/localtime links to /usr/share/zoneinfo/<zone>
inline std::string system_timezone() {
    std::error_code missing;
    const std::string target = std::filesystem::read_symlink("/etc/localtime", missing).string();
    const std::string folder = "zoneinfo/";
    const size_t at = target.find(folder);
    return at == std::string::npos ? std::string() : target.substr(at + folder.size());
}

inline int __system_property_get(const char* name, char* value) {
    std::string found;
    if (strcmp(name, "persist.sys.locale") == 0) found = system_locale();
    else if (strcmp(name, "persist.sys.timezone") == 0) found = system_timezone();
    if (found.size() >= PROP_VALUE_MAX) found.clear();
    strcpy(value, found.c_str());
    return static_cast<int>(found.size());
}
