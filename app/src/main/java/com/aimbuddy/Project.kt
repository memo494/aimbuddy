package com.aimbuddy

/** Where the project lives on GitHub: the page the app links to, and the place it updates itself and its models from. */
object Project {
    const val OWNER = "1337Xcode"
    const val REPOSITORY = "AimBuddy"
    const val BRANCH = "master"

    const val URL = "https://github.com/$OWNER/$REPOSITORY"
    const val LICENSE_URL = "$URL/blob/$BRANCH/LICENSE"

    /** The guide to getting Shizuku running, for a phone that does not have it yet. */
    const val SHIZUKU_GUIDE_URL = "$URL/blob/$BRANCH/docs/ShizukuSetup.md"

    /** The project's published releases, which the app reads to see whether there is a newer version. */
    const val RELEASES_URL = "https://api.github.com/repos/$OWNER/$REPOSITORY/releases?per_page=10"

    /** The page of those releases, where a person downloads one by hand. */
    const val RELEASES_PAGE_URL = "$URL/releases"

    /** Where the model store's files are served from: this fork's `model` folder, which carries General 3 (the upstream repo cannot receive it). Releases and links still point at the upstream project above. */
    const val STORE_OWNER = "memo494"
    const val STORE_URL = "https://raw.githubusercontent.com/$STORE_OWNER/$REPOSITORY/$BRANCH/model"
}
