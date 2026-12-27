// For compilers that support precompilation, includes "wx/wx.h".
#include <wx/wxprec.h>
#ifndef WX_PRECOMP
#include "wx/wx.h"
#endif

#include "./app.h"

wxAppConsole *wxCreateApp() {
    wxAppConsole::CheckBuildOptions(WX_BUILD_OPTIONS_SIGNATURE, "your program"); 
    return new wxStfApp; 
}

wxAppInitializer wxTheAppInitializer((wxAppInitializerFunction) wxCreateApp);

#ifdef STF_FINALIZE_PYTHON_AFTER_WXENTRY
static int ExitAfterWxEntry(int result)
{
    // wxEntry has now destroyed native event handlers and their Python
    // callbacks. Exit_wxPython restored the main thread's GIL before cleanup.
    if (wxStfApp::FinalizePython() < 0 && result == 0)
        return 120;
    return result;
}

#ifdef __WXMSW__
extern "C" int WINAPI WinMain(wxIN HINSTANCE hInstance,
                             wxIN_OPT HINSTANCE hPrevInstance,
                             wxIN wxCmdLineArgType lpCmdLine,
                             wxIN int nCmdShow)
{
    wxDISABLE_DEBUG_SUPPORT();
    return ExitAfterWxEntry(wxEntry(hInstance, hPrevInstance, lpCmdLine, nCmdShow));
}
#else
int main(int argc, char **argv)
{
    wxDISABLE_DEBUG_SUPPORT();
    return ExitAfterWxEntry(wxEntry(argc, argv));
}
#endif
#else
IMPLEMENT_WXWIN_MAIN
#endif
IMPLEMENT_WX_THEME_SUPPORT
